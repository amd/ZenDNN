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
"""The isolation of the family modules: a family's keys change no plan of another family (key isolation), a key a
family adds to the cases changes no case of another family (case isolation), and a change rewrites no fixture of a
family whose files it leaves (fixture isolation, plan_cases.py isolation)."""

import contextlib
import dataclasses
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_cases  # noqa: E402
from helpers import SCHEMA  # noqa: E402

from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.candidates import parse_settings  # noqa: E402
from native_brgemm_tuning.plan.families import FLAGS as FAMILY_FLAGS  # noqa: E402
from native_brgemm_tuning.schema import fixture_tables  # noqa: E402

# The cases of each family the key isolation plans, a third of them from the N block's draw (nb, unit_tiles with nb,
# and the keys of an M = 1 call, which the fixtures' draw does not set).
CASES = 60
NB_CASES = 20
# The INT8 tile's fields, which every plan carries and only the plans of the INT8 tile read.
INT8_TILE_FIELDS = tuple(f.name for f in dataclasses.fields(PL.Plan) if f.name.startswith("int8_")
                         or f.name == "paired_wider")


def extremes(spec):
    """The extreme legal values of a key: both of a bool, every value of an enum, the shortest and the longest
    list, the least and the largest integer."""
    if spec.type == "bool":
        values = [False, True]
    elif spec.type == "enum":
        values = list(spec.values)
    elif spec.type == "list":
        values = [list(spec.must_contain), sorted(spec.values, reverse=True)]
    elif spec.values is not None:
        values = [min(spec.values), max(spec.values)]
    else:
        values = [spec.min, spec.max]
    return [v for v in values if spec.check(v) is None]


def family_configs(family):
    """Configs of the extreme values of the family's keys: each key alone, and all at once at their first and at
    their last values."""
    keys = [SCHEMA.key(k) for k in plan_cases.FAMILY_MODULE[family].KEYS]
    out = [{k.name: v} for k in keys for v in extremes(k)]
    if keys:
        out += [{k.name: extremes(k)[0] for k in keys}, {k.name: extremes(k)[-1] for k in keys}]
    return out


def family_cases(family):
    """(problem, machine, parameters) of the family's first cases whose config parses, of the fixtures' draw and of
    the N block's draw."""
    out = []
    for draw, count in ((plan_cases.draw_of(family), CASES - NB_CASES), (plan_cases.draw_of(family, True), NB_CASES)):
        taken = 0
        for c in plan_cases.family_cases(draw, family):
            try:
                cfg = parse_settings(c.cfg, SCHEMA) if c.cfg != "-" else {}
            except ValueError:
                continue
            out.append((c.problem(), c.uarch(), PL.params_from_config(cfg, SCHEMA)))
            taken += 1
            if taken == count:
                break
    return out


def plan_fields(p, u, hp, drop=()):
    q = PL.heuristic_plan(p, u, hp, SCHEMA)
    return {k: v for k, v in dataclasses.asdict(q).items() if k not in drop}, PL.validate_plan(q, p, SCHEMA)


class TestKeyIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {f: family_cases(f) for f in plan_cases.FAMILIES}

    def changed(self, family, other):
        """The cases of other whose plan some config of family's keys changes (the INT8 tile's fields of a plan
        of a family other than INT8's and INT4's left out)."""
        drop = INT8_TILE_FIELDS if family == "int8" and other not in ("int8", "int4") else ()
        changed = 0
        for p, u, hp in self.cases[other]:
            base = plan_fields(p, u, hp, drop)
            changed += any(plan_fields(p, u, dict(hp, **cfg), drop) != base for cfg in family_configs(family))
        return changed

    def test_a_familys_keys_change_no_plan_of_another_family(self):
        for family in plan_cases.FAMILIES:
            for other in plan_cases.FAMILIES:
                if other == family or family in plan_cases.FAMILY_MODULE[other].BUILDS_ON:
                    continue
                with self.subTest(keys=family, plans=other):
                    self.assertEqual(self.changed(family, other), 0)

    def test_a_familys_keys_change_its_plans(self):
        # The keys of a family's table, and of a family another builds on, are read by its rules.
        for family in plan_cases.FAMILIES:
            if plan_cases.FAMILY_MODULE[family].KEYS:
                with self.subTest(keys=family):
                    self.assertGreater(self.changed(family, family), 0)
        self.assertEqual(plan_cases.FAMILY_MODULE["int4"].BUILDS_ON, ("int8",))
        self.assertGreater(self.changed("int8", "int4"), 0)
        # The families of the GGML formats build on int8 alone: int4's keys change none of their plans.
        for family in plan_cases.GGML_FAMILIES:
            self.assertEqual(plan_cases.FAMILY_MODULE[family].BUILDS_ON, ("int8",), family)
            self.assertGreater(self.changed("int8", family), 0, family)

    def test_every_key_of_a_family_has_two_extremes(self):
        # extremes() keeps the legal values only: a key whose least or largest value were illegal (a step or a power
        # of two the range misses) would be tested at one value.
        for family, module in plan_cases.FAMILY_MODULE.items():
            for name in module.KEYS:
                self.assertGreaterEqual(len(extremes(SCHEMA.key(name))), 2, "%s of %s" % (name, family))

    def test_the_extremes_are_legal(self):
        for family in plan_cases.FAMILIES:
            for cfg in family_configs(family):
                for k, v in cfg.items():
                    self.assertIsNone(SCHEMA.key(k).check(v), (k, v))
        self.assertEqual(extremes(SCHEMA.key("int8_cw")), [[16], [32, 16]])


class TestCaseIsolation(unittest.TestCase):
    def test_the_places_of_the_draw(self):
        # In each table of the draw, the generic keys and the families' with a place take each place of
        # 0 .. n - 1 once, and every key of a family's entries is of the family's table.
        for table, generic in plan_cases.GENERIC_CASE_KEYS.items():
            places = [e[0] for e in generic] + [e[0] for m in PL.FAMILY_MODULES for e in m.CASE_KEYS.get(table, ())
                                                if e[0] is not None]
            self.assertEqual(sorted(places), list(range(len(places))), table)
        for family, module in plan_cases.FAMILY_MODULE.items():
            for entries in module.CASE_KEYS.values():
                self.assertLessEqual({k for _, k, _ in entries}, set(module.KEYS), family)

    def test_a_key_a_family_adds_changes_no_other_familys_cases(self):
        # Keys the BF16 module adds to the cases (a rule key and a pin without a place) draw from its own stream:
        # every other family's case, and every field but the config of a BF16 case, stay; a BF16 case's config
        # is its config of before with the keys it drew after it.
        bf16 = plan_cases.FAMILY_MODULE["bf16"]
        added = dict(bf16.CASE_KEYS, rule=bf16.CASE_KEYS["rule"] + ((None, "bf16_added_pct", ["1", "2"]),),
                     pin=((None, "bf16_added_rows", ["3"]),))
        before = plan_cases.cases(plan_cases.SEED, 4000)
        plan_cases._draw.cache_clear()
        try:
            with unittest.mock.patch.dict(bf16.CASE_KEYS, added):
                after = plan_cases.cases(plan_cases.SEED, 4000)
        finally:
            plan_cases._draw.cache_clear()
        drew = 0
        for a, b in zip(before, after):
            if plan_cases.family_of(a.dtype) != "bf16":
                self.assertEqual(a, b)
                continue
            self.assertEqual(a._replace(cfg=""), b._replace(cfg=""))
            extra = b.cfg[len(a.cfg):] if a.cfg != "-" else ""
            self.assertEqual(b.cfg, a.cfg + extra if a.cfg != "-" else "-")
            drew += "bf16_added_pct=" in extra or "bf16_added_rows=" in extra
        self.assertEqual(len(after), 4000)
        self.assertGreater(drew, 0)

    def test_a_key_a_family_adds_reaches_the_families_that_build_on_it(self):
        # A key the INT8 module adds without a place reaches the cases of INT8 and of INT4 (which builds on INT8),
        # each from its own family's stream; every other family's case stays.  The module's keys without a place
        # (the per-channel tile's wide calls, u8 view and requests) and the items of the machine model its cases
        # set draw from that stream too, after the keys of the shared draw, which stay as they are in every case.
        int8 = plan_cases.FAMILY_MODULE["int8"]
        added = dict(int8.CASE_KEYS, rule=int8.CASE_KEYS["rule"] + ((None, "int8_added_pct", ["1", "2"]),))
        own = {k for entries in added.values() for place, k, _ in entries if place is None}
        self.assertGreater(len(own), 1)

        def parts(cfg):
            """(the settings of the shared draw, those of the family's own stream) of a case's config."""
            items = [] if cfg == "-" else cfg.split(",")
            shared = [kv for kv in items if kv.partition("=")[0] not in own]
            # The keys of the family's stream come after those of the shared draw.
            self.assertEqual(items[:len(shared)], shared, cfg)
            return shared, items[len(shared):]

        before = plan_cases.cases(plan_cases.SEED, 4000)
        plan_cases._draw.cache_clear()
        try:
            with unittest.mock.patch.dict(int8.CASE_KEYS, added):
                after = plan_cases.cases(plan_cases.SEED, 4000)
        finally:
            plan_cases._draw.cache_clear()
        drew = {"int8": 0, "int4": 0}
        for a, b in zip(before, after):
            family = plan_cases.family_of(a.dtype)
            if family not in drew:
                self.assertEqual(a, b)
                continue
            self.assertEqual(a._replace(cfg="", model=()), b._replace(cfg="", model=()))
            # A case whose shared draw set no key ("-") may take the keys of the family's stream alone.
            (shared_a, own_a), (shared_b, own_b) = parts(a.cfg), parts(b.cfg)
            self.assertEqual(shared_a, shared_b, (a.cfg, b.cfg))
            self.assertFalse(any(kv.startswith("int8_added_pct=") for kv in own_a), a.cfg)
            drew[family] += any(kv.startswith("int8_added_pct=") for kv in own_b)
        self.assertGreater(drew["int8"], 0)
        self.assertGreater(drew["int4"], 0)


    def test_every_flag_is_declared_and_set_by_the_cases_of_a_family(self):
        # Each flag of the dump (the library's kNativeUarchFlags) is declared by one family module (FLAGS), which
        # the tuner gathers as the library's registry does, and set by the cases of some family (CASE_MODEL).
        self.assertEqual(plan_cases.flag_breaks(), [])
        self.assertEqual(sorted(FAMILY_FLAGS), sorted(fixture_tables()["flags"]))
        # A module whose cases forget its flag, a flag of the dump no module declares, one two modules declare and
        # one the dump lacks each break the rule once.
        with unittest.mock.patch.object(plan_cases.FAMILY_MODULE["int8"], "CASE_MODEL", ()):
            found = plan_cases.flag_breaks()
        self.assertEqual(len(found), 1, found)
        self.assertIn("flag int8_wide_dot: no family module's cases set it (CASE_MODEL)", found[0])
        found = plan_cases.flag_breaks(tuple(fixture_tables()["flags"]) + ("planted_flag",))
        self.assertEqual(len(found), 2, found)
        self.assertIn("flag planted_flag: no family module declares it", found[0])
        with unittest.mock.patch.object(plan_cases.FAMILY_MODULE["int4"], "FLAGS", ("int8_wide_dot",), create=True):
            found = plan_cases.flag_breaks()
        self.assertEqual(found, ["flag int8_wide_dot: declared by the modules int8, int4, not by one"])
        with unittest.mock.patch.object(plan_cases.FAMILY_MODULE["bf16"], "FLAGS", ("planted_flag",), create=True):
            found = plan_cases.flag_breaks()
        self.assertEqual(found, ["flag planted_flag of the module bf16: not a flag of the dump (uarch_keys.flags of "
                                 "its tuning file)"])

    def test_the_items_of_the_machine_model_a_familys_cases_set(self):
        # The INT8 module's rules read int8_wide_dot: the cases of INT8, and of INT4, which builds on it, set the
        # item after the columns of their lines, drawn from their family's own stream; the lines of the other
        # families' cases have the columns alone.
        self.assertEqual(plan_cases.model_items("int8"), plan_cases.FAMILY_MODULE["int8"].CASE_MODEL)
        self.assertEqual(plan_cases.model_items("int4"), plan_cases.FAMILY_MODULE["int8"].CASE_MODEL)
        self.assertEqual([plan_cases.model_items(f) for f in ("bf16", "f32", "f16")], [(), (), ()])
        self.assertEqual([item for item, _, _ in plan_cases.model_items("int8")], ["int8_wide_dot"])
        set_it = {"int8": 0, "int4": 0}
        for nb in (False, True):
            cs = plan_cases.cases(plan_cases.NB_SEED if nb else plan_cases.SEED, 3000, nb=nb)
            for c in cs:
                family = plan_cases.family_of(c.dtype)
                columns = c.line().split()
                self.assertEqual(columns[15:], list(c.model))
                if family not in set_it:
                    self.assertEqual((c.model, len(columns)), ((), 15), c.line())
                    self.assertFalse(c.uarch().has("int8_wide_dot"))
                    continue
                self.assertIn(c.model, ((), ("int8_wide_dot=1",)), c.line())
                self.assertEqual(c.uarch().has("int8_wide_dot"), bool(c.model))
                # The compute model's values of a dump (--uarch) come before the case's own.
                self.assertEqual(c.uarch("int8_wide_dot=1,int8_ipc=3").has("int8_wide_dot"), True)
                self.assertEqual(c.uarch("int8_wide_dot=0").has("int8_wide_dot"), bool(c.model))
                set_it[family] += bool(c.model)
            share = plan_cases.FAMILY_MODULE["int8"].CASE_MODEL[0][1]
            for family, n in set_it.items():
                total = len(plan_cases.family_cases(cs, family))
                self.assertTrue(share - 8 < 100.0 * n / total < share + 8, (family, n, total))
            set_it = dict.fromkeys(set_it, 0)
        # A module without the items draws none: without the INT8 module's, every line has the columns alone, and
        # the cases of the other families, with the columns of every case but its config, stay as they are.
        before = plan_cases.cases(plan_cases.SEED, 3000)
        plan_cases._draw.cache_clear()
        try:
            with unittest.mock.patch.object(plan_cases.FAMILY_MODULE["int8"], "CASE_MODEL", ()):
                after = plan_cases.cases(plan_cases.SEED, 3000)
        finally:
            plan_cases._draw.cache_clear()
        self.assertTrue(all(c.model == () for c in after))
        for a, b in zip(before, after):
            if plan_cases.family_of(a.dtype) in set_it:
                self.assertEqual(a._replace(cfg="", model=()), b._replace(cfg=""))
            else:
                self.assertEqual(a, b)
        # A machine given to every case (--machine) fixes its items too.
        m = plan_cases.parse_machine("49152,1048576,134217728,8,32,int8_wide_dot=1")
        self.assertEqual(m, (49152, 1048576, 134217728, 8, 32, ("int8_wide_dot=1",)))
        self.assertEqual(plan_cases.parse_machine("49152,1048576,33554432,8,8")[5], ())
        fixed = plan_cases.cases(plan_cases.SEED, 200, machine=m)
        self.assertTrue(all(c.model == ("int8_wide_dot=1",) and c.uarch().has("int8_wide_dot") and c.dom == 32
                            for c in fixed))
        for bad in ("49152,1048576,33554432,8", "49152,1048576,33554432,8,8,1", "1,2,3,4,5,int8_wide_dot=2",
                    "1,2,3,4,5,no_item=1", "a,2,3,4,5"):
            with self.assertRaises(ValueError):
                plan_cases.parse_machine(bad)


class TestFixtureIsolation(unittest.TestCase):
    T, M = plan_cases.TUNER, plan_cases.LIBRARY

    def fixture(self, family):
        return self.T + "fixtures/plan_check_%s.json" % family

    def test_the_rule(self):
        breaks = plan_cases.isolation_breaks
        # A family's change rewrites its fixture and those of the families that build on it.
        self.assertEqual(breaks([self.T + "plan/families/bf16.py", self.fixture("bf16")]), [])
        self.assertEqual(breaks([self.M + "brgemm/families/int8/int8_plan.cpp", self.fixture("int8"),
                                 self.fixture("int4")]), [])
        self.assertEqual(breaks([self.M + "brgemm/kernel/gemv/native_gemv_float.cpp", self.fixture("f32"),
                                 self.fixture("f16")]), [])
        # Not another family's: nor do its tests or documents.
        self.assertEqual(breaks([self.T + "plan/families/bf16.py", self.fixture("bf16"), self.fixture("int8")]),
                         ["int8"])
        self.assertEqual(breaks([self.M + "brgemm/families/int4/int4_plan.cpp", self.fixture("int8")]), ["int8"])
        self.assertEqual(breaks([self.T + "tests/families/test_f16.py", self.T + "README.md", self.fixture("f16")]),
                         ["f16"])
        # Nor does a file no plan reads: the execution, the tuner's commands, backends and A/B gate.
        for other in (self.T + "tune.py", self.T + "backends/replay.py", self.T + "ab/ab.py", self.T + "export.py",
                      self.M + "brgemm/looper/native_brgemm_looper.cpp", self.M + "native_matmul.cpp"):
            self.assertEqual(breaks([self.T + "plan/families/int8.py", self.fixture("bf16"), other]), ["bf16"], other)
            self.assertEqual(plan_cases.changed_parts([other]), (False, [], []), other)
        # A change of the core may rewrite every fixture.
        every = [self.fixture(f) for f in plan_cases.FAMILIES]
        for core in (self.M + "brgemm/planner/native_planner.cpp", self.T + "tests/plan_cases.py",
                     self.T + "plan/core.py", self.T + "fixtures/schema_dump.json",
                     self.M + "brgemm/kernel/native_kernel_registry.cpp",
                     self.M + "brgemm/looper/native_family_traits.hpp", self.M + "brgemm/looper/CMakeLists.txt",
                     self.T + "plan_dump/plan_dump.cpp"):
            self.assertEqual(breaks([core] + every), [], core)
        self.assertEqual(plan_cases.changed_parts([self.M + "brgemm/kernel/int8/native_int4_ukernel.cpp",
                                                   "docs/runtime_env.md", self.T + "tunings/x.json"]),
                         (False, ["int4", "q4_0", "q4_k"], []))
        # The rules of the INT8 tile over an s4 weight are int8's: they may rewrite the s4 families' fixtures; int4's
        # module may rewrite only its own.
        s4_rules = self.M + "brgemm/families/int8/int8_s4_plan.cpp"
        self.assertEqual(breaks([s4_rules, self.fixture("int4"), self.fixture("q4_0"), self.fixture("q4_k")]), [])
        self.assertEqual(breaks([self.M + "brgemm/families/int4/int4_plan.cpp", self.fixture("int4"),
                                 self.fixture("q4_0")]), ["q4_0"])
        # A family's README changes no plan.
        self.assertEqual(breaks([self.M + "brgemm/families/bf16/README.md", self.fixture("bf16")]), ["bf16"])
        # The INT8 tile's plan fields (and their defaults, in int8_plan.cpp) are the INT8 module's: the dump prints
        # them for the plans of the INT8 tile only, so their change rewrites the INT8 and INT4 fixtures.
        fields = self.M + "brgemm/families/int8/int8_plan_fields.hpp"
        self.assertEqual(breaks([fields, self.fixture("int8"), self.fixture("int4")]), [])
        self.assertEqual(breaks([fields, self.fixture("int8"), self.fixture("bf16")]), ["bf16"])

    def test_the_format_modules(self):
        # A weight format's module (its descriptor and decode) is a file of the families that plan its weights
        # (the format's, and those of the GGML formats stored as it), so its change rewrites their fixtures and
        # those of the families that build on them; the registry, the header of the decodes and the decode they
        # specialize are the core's, and the modules' README a document.
        breaks = plan_cases.isolation_breaks
        planned = {"bf16": ["bf16"], "f32": ["f32"], "f16": ["f16"], "s8": ["int8", "q8_0"],
                   "s4": ["int4", "q4_0", "q4_k"], "q4_0": ["q4_0"], "q8_0": ["q8_0"], "q4_k": ["q4_k"]}
        ggml = {g["name"] for g in fixture_tables()["ggml"]}
        for fmt, families in planned.items():
            path = self.M + "formats/%s%s/%s_format.hpp" % ("ggml/" if fmt in ggml else "", fmt, fmt)
            self.assertEqual(plan_cases.changed_parts([path]), (False, families, []), path)
        s4 = self.M + "formats/s4/s4_format.hpp"
        self.assertEqual(breaks([s4, self.fixture("int4")]), [])
        self.assertEqual(breaks([s4, self.fixture("int4"), self.fixture("q4_0"), self.fixture("q4_k")]), [])
        self.assertEqual(breaks([s4, self.fixture("bf16")]), ["bf16"])
        self.assertEqual(breaks([self.M + "formats/s4/s4_decode.hpp", self.fixture("int4"), self.fixture("int8")]),
                         ["int8"])
        self.assertEqual(breaks([self.M + "formats/s8/s8_decode.hpp", self.fixture("int8"), self.fixture("int4")]),
                         [])
        every = [self.fixture(f) for f in plan_cases.FAMILIES]
        for core in (self.M + "formats/native_formats.hpp", self.M + "formats/native_decodes.hpp",
                     self.M + "formats/ggml/native_ggml_formats.hpp",
                     self.M + "brgemm/kernel/native_decode.hpp", self.M + "common/native_format_desc.hpp",
                     self.M + "formats/CMakeLists.txt"):
            self.assertEqual(plan_cases.changed_parts([core]), (True, [], []), core)
            self.assertEqual(breaks([core] + every), [], core)
        self.assertEqual(plan_cases.changed_parts([self.M + "formats/README.md"]), (False, [], []))
        self.assertEqual(breaks([self.M + "formats/README.md", self.fixture("int4")]), ["int4"])

    def test_only_the_plans_of_the_int8_tile_print_its_fields(self):
        # A field of the INT8 tile is on the dump's lines of s8 and s4 plans only, so that it reaches the fixtures
        # of the families of the INT8 tile only.
        seen = set()
        for c in plan_cases.cases(count=600) + plan_cases.cases(plan_cases.NB_SEED, 300, nb=True):
            line = plan_cases.tuner_line(c, SCHEMA)
            if line != "BADCFG":
                p = c.problem()
                self.assertEqual(" rows=" in line and " scheme=" in line, p.int8, line)
                seen.add(p.dtype)
        self.assertEqual(seen, {"bf16", "f32", "f16", "s8", "s4"})

    def test_the_schema_fixture_by_its_content(self):
        # A change of the schema fixture is a family's where it adds, removes or changes keys of the family, or
        # changes the entry of a format it plans but for its routes and the fields the shared draw reads, alone;
        # any other change, or one whose texts are not known, is the core's.
        with open(os.path.join(os.path.dirname(plan_cases.__file__), "..", "fixtures", "schema_dump.json"),
                  encoding="utf-8") as f:
            text = f.read()
        doc = json.loads(text)

        def changed(edit):
            d = json.loads(text)
            edit(d)
            return json.dumps(d, indent=1) + "\n"

        def key(d, name):
            return next(k for k in d["keys"] if k["name"] == name)

        def drop(d, name):
            d["keys"] = [k for k in d["keys"] if k["name"] != name]

        def entry(d, name):
            return next(f for f in d["formats"] if f["name"] == name)

        schema = plan_cases.SCHEMA_FIXTURE
        paths = [schema, self.fixture("bf16"), self.fixture("int8")]
        bf16_key = (text, changed(lambda d: key(d, "bf16_narrow_n").update(max=2)))
        self.assertEqual(plan_cases.schema_parts(*bf16_key), (False, ["bf16"]))
        self.assertEqual(plan_cases.isolation_breaks(paths, bf16_key), ["int8"])
        self.assertEqual(plan_cases.isolation_breaks(paths[:2], bf16_key), [])
        added = (changed(lambda d: drop(d, "int8_kc")), text)
        self.assertEqual(plan_cases.schema_parts(*added), (False, ["int8"]))
        self.assertEqual(plan_cases.isolation_breaks(paths + [self.fixture("int4")], added), ["bf16"])
        s4_entry = (text, changed(lambda d: entry(d, "s4").update(scale_bytes=[4])))
        self.assertEqual(plan_cases.schema_parts(*s4_entry), (False, ["int4"]))
        self.assertEqual(plan_cases.isolation_breaks(paths, s4_entry), ["bf16", "int8"])
        self.assertEqual(plan_cases.isolation_breaks([schema, self.fixture("int4")], s4_entry), [])
        for core in (changed(lambda d: key(d, "nr").update(max=64)), changed(lambda d: d["uarch"].clear()),
                     changed(lambda d: d["keys"].reverse()), changed(lambda d: d["formats"].reverse()),
                     changed(lambda d: entry(d, "s4")["routes"][0].update(family="int8")),
                     changed(lambda d: entry(d, "s4").update(grouped=False)), "not json"):
            self.assertEqual(plan_cases.schema_parts(text, core)[0], True)
            self.assertEqual(plan_cases.isolation_breaks(paths, (text, core)), [])
        self.assertEqual(plan_cases.isolation_breaks(paths), [])
        self.assertEqual(len(doc["keys"]), len(SCHEMA.keys))

    def test_the_rows_of_the_family_table(self):
        # A module builds its rows of the family table in its header, so a member a family sets is a change of
        # the family (and of the families that build on it); the table that gathers the rows is the core's.
        breaks = plan_cases.isolation_breaks
        rows = {"bf16": "bf16/bf16_plan.hpp", "int8": "int8/int8_plan.hpp", "int4": "int4/int4_plan.hpp",
                "f16": "f16/f16_plan.hpp", "q4_0": "ggml/q4_0/q4_0_plan.hpp", "q8_0": "ggml/q8_0/q8_0_plan.hpp",
                "q4_k": "ggml/q4_k/q4_k_plan.hpp"}
        for family, header in rows.items():
            path = self.M + "brgemm/families/" + header
            self.assertEqual(plan_cases.changed_parts([path]), (False, [family], []), path)
            builders = [f for f in plan_cases.FAMILIES if family in plan_cases.FAMILY_MODULE[f].BUILDS_ON]
            self.assertEqual(breaks([path, self.fixture(family)] + [self.fixture(f) for f in builders]), [], path)
        self.assertEqual(breaks([self.M + "brgemm/families/int8/int8_plan.hpp", self.fixture("int8"),
                                 self.fixture("bf16")]), ["bf16"])
        self.assertTrue(plan_cases.changed_parts([self.M + "brgemm/planner/native_family_plan.cpp"])[0])
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        if not os.path.isdir(os.path.join(repo, self.M)):
            self.skipTest("the tuner outside its repository")
        for family, header in rows.items():
            with open(os.path.join(repo, self.M, "brgemm/families", header), encoding="utf-8") as f:
                self.assertIn("constexpr native_family_plan_t native_%s_family_plan()" % family, f.read(), header)

    def test_the_core_holds_what_plans_read(self):
        # Every module of the tuner the cases and the plan mirror load, and every file the planning code of the
        # library includes, is a file of the core or of a family: a change to one is never taken for a change
        # that leaves the plans.
        def kept(path):
            return plan_cases.core_file(path) or any(path.startswith(p) for p in plan_cases.FAMILY_FILES.values())

        here = os.path.dirname(os.path.abspath(__file__))
        tools = os.path.dirname(os.path.dirname(here))
        repo = os.path.dirname(tools)
        code = ("import sys; sys.path[:0] = [%r, %r]; import plan_cases as P; s = P.schema_mod.load_schema(); "
                "[P.tuner_line(c, s) for n in (False, True) for c in P.cases(count=300, nb=n)]; "
                "print('\\n'.join(m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)))"
                % (here, tools))
        out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
        package = os.path.join(tools, "native_brgemm_tuning") + os.sep
        loaded = sorted({os.path.relpath(f, repo).replace(os.sep, "/") for f in out.split()
                         if os.path.abspath(f).startswith(package)})
        self.assertIn(self.T + "plan/core.py", loaded)
        self.assertEqual([f for f in loaded if not kept(f)], [])
        if not os.path.isdir(os.path.join(repo, self.M)):
            self.skipTest("the tuner outside its repository")
        src = os.path.join(repo, "zendnnl", "src")
        include = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
        todo = [os.path.join(repo, self.T, "plan_dump", "plan_dump.cpp")]
        for pattern in ("brgemm/planner/*.cpp", "brgemm/families/*/*_plan.cpp", "brgemm/families/*/*_cost.cpp",
                        "brgemm/families/*/*_keys.cpp", "brgemm/families/ggml/*/*_plan.cpp",
                        "brgemm/families/ggml/*/*_keys.cpp"):
            todo += glob.glob(os.path.join(repo, self.M, pattern))
        seen = set()
        while todo:
            f = os.path.normpath(todo.pop())
            if f in seen:
                continue
            seen.add(f)
            with open(f, encoding="utf-8", errors="replace") as fh:
                names = include.findall(fh.read())
            for name in names:
                places = (os.path.join(src, name), os.path.join(os.path.dirname(f), name))
                todo += [p for p in places if os.path.isfile(p)][:1]
        reached = sorted(os.path.relpath(f, repo).replace(os.sep, "/") for f in seen)
        self.assertIn(self.M + "brgemm/looper/native_family_traits.hpp", reached)
        self.assertIn(self.M + "formats/native_formats.hpp", reached)
        self.assertIn(self.M + "formats/s4/s4_format.hpp", reached)
        self.assertEqual([f for f in reached if f.startswith(self.M) and not kept(f)], [])

    def test_the_files_of_the_families(self):
        # Every family has its files: its module of the tuner and the files of its kernels and of its weight
        # format's module in the repository; every format module is the files of the families that plan its
        # weights: its format's family, and those of the GGML formats stored as it.
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        if not os.path.isdir(os.path.join(repo, self.M)):
            self.skipTest("the tuner outside its repository")
        self.assertEqual(list(plan_cases.FAMILY_FILES), list(plan_cases.FAMILIES))
        for family, paths in plan_cases.FAMILY_FILES.items():
            module = os.path.relpath(plan_cases.FAMILY_MODULE[family].__file__, repo).replace(os.sep, "/")
            self.assertIn(module, paths)
            for path in paths:
                if "/kernel/" in path or "/formats/" in path or path.startswith(self.T):
                    where, prefix = os.path.split(os.path.join(repo, path))
                    self.assertTrue(any(name.startswith(prefix) for name in os.listdir(where)), path)
        formats = os.path.join(repo, self.M, "formats")
        group = os.path.join(formats, "ggml")
        modules = sorted(d for d in os.listdir(formats) if os.path.isdir(os.path.join(formats, d)) and d != "ggml")
        modules += sorted("ggml/" + d for d in os.listdir(group) if os.path.isdir(os.path.join(group, d)))
        self.assertIn("s4", modules)
        ggml = {g["name"]: g for g in fixture_tables()["ggml"]}
        # The GGML formats' modules are the folders of the group ggml/, one a format.
        self.assertEqual([m for m in modules if m.startswith("ggml/")], sorted("ggml/" + n for n in ggml))
        for module in modules:
            folder = self.M + "formats/%s/" % module
            name = module.rsplit("/", 1)[-1]
            owners = [f for f, paths in plan_cases.FAMILY_FILES.items() if folder in paths]
            own = ggml[name]["family"] if name in ggml else plan_cases.family_of(name)
            want = sorted({own} | {g["family"] for g in ggml.values() if g["storage"] == name},
                          key=plan_cases.FAMILIES.index)
            self.assertEqual(owners, want, "%s is the files of the families that plan its weights" % folder)

    @unittest.skipUnless(shutil.which("git"), "no git")
    def test_the_command(self):
        # On a repository whose change of the BF16 module rewrote the BF16 and the INT8 fixtures, the command
        # names the INT8 one; with the INT8 fixture back, isolation holds.
        with tempfile.TemporaryDirectory() as d:
            def git(*args):
                subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t"] + list(args),
                               check=True, capture_output=True)

            def write(path, text):
                os.makedirs(os.path.dirname(os.path.join(d, path)), exist_ok=True)
                with open(os.path.join(d, path), "w") as f:
                    f.write(text)

            def run():
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = plan_cases.main(["isolation", "--base", "HEAD", "--repo", d])
                return rc, out.getvalue()

            git("init", "-q")
            for path in (self.T + "plan/families/bf16.py", self.fixture("bf16"), self.fixture("int8")):
                write(path, "0\n")
            git("add", "-A")
            git("commit", "-q", "-m", "base")
            for path in (self.T + "plan/families/bf16.py", self.fixture("bf16"), self.fixture("int8")):
                write(path, "1\n")
            rc, out = run()
            self.assertEqual(rc, 1)
            self.assertIn("plan_check_int8.json changed, but no file of int8", out)
            write(self.fixture("int8"), "0\n")
            self.assertEqual(run()[0], 0)
            # From a subdirectory: a new file of the library is seen, as the family's.
            write(self.M + "brgemm/families/int8/int8_new.cpp", "1\n")
            write(self.fixture("int8"), "1\n")
            paths, schema = plan_cases.changed_since(os.path.join(d, self.T, "plan"), "HEAD")
            self.assertIn(self.M + "brgemm/families/int8/int8_new.cpp", paths)
            self.assertIsNone(schema)
            self.assertEqual(plan_cases.isolation_breaks(paths), [])
            # A failure of git ends the command with git's message.
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                plan_cases.main(["isolation", "--base", "no-such-ref", "--repo", d])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("isolation: git merge-base no-such-ref HEAD failed: ", err.getvalue())

    @unittest.skipUnless(shutil.which("git"), "no git")
    def test_a_moved_file_counts_by_both_paths(self):
        # A file of the core moved into a family's folder is a change of the core (its old path) and of the
        # family (its new one).
        with tempfile.TemporaryDirectory() as d:
            def git(*args):
                subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t"] + list(args),
                               check=True, capture_output=True)

            core = self.M + "brgemm/planner/native_grid.cpp"
            moved = self.M + "brgemm/families/bf16/bf16_grid.cpp"
            os.makedirs(os.path.join(d, os.path.dirname(core)))
            os.makedirs(os.path.join(d, os.path.dirname(moved)))
            with open(os.path.join(d, core), "w") as f:
                f.write("int grid;\n" * 20)
            git("init", "-q")
            git("add", "-A")
            git("commit", "-q", "-m", "base")
            git("mv", core, moved)
            paths, _ = plan_cases.changed_since(d, "HEAD")
            self.assertEqual(paths, sorted([core, moved]))
            self.assertEqual(plan_cases.changed_parts(paths)[:2], (True, ["bf16"]))


if __name__ == "__main__":
    unittest.main()
