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
"""The tuner against the planner's schema: every key, match key, name, rule feature and
comparison, kernel kind, plan-line field and hardware field the planner's schema dump
gives is one the tuner reads, mirrors and writes.

The planner's own test, NativeConfigSchema.TheTunerFollowsThePlanner, compares its dump
with fixtures/schema_dump.json; these tests compare the fixture with the tuner's code.
ZENDNNL_NATIVE_SCHEMA names another dump (a JSON file or the log of the SchemaDump gtest,
for example of the build under test), which must then agree with the fixture and pass
the same checks.
"""

import os
import sys
import unittest
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import SCHEMA, UARCH  # noqa: E402

from native_brgemm_tuning import candidates as C  # noqa: E402
from native_brgemm_tuning import export as E  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning import problems as P  # noqa: E402
from native_brgemm_tuning import rules as R  # noqa: E402
from native_brgemm_tuning import schema as S  # noqa: E402


def problem(d: str, m: int) -> P.Problem:
    """A problem of weight type d: an s4 weight in groups of 128, a GGML format's weight per group, in its groups
    and scales."""
    f = P.FORMATS[d]
    if d in S.GGML_FAMILIES:
        return P.Problem(d, m, 4096, 4096, int8_scheme="per_group", group=f["group"] if f["grouped"] else 0,
                         scale_bytes=f["scale_bytes"][0] if f["grouped"] else 0)
    return P.Problem(d, m, 4096, 4096, group=128 if d == "s4" else 0)


# Problems of every weight type the planner serves, at a decode and a prefill M.
PROBLEMS = [problem(d, m) for d in P.DTYPES for m in (8, 2048)]
# The schema members that do not depend on the machine of the dump.
SHARED = ("format", "version", "keys", "match_keys", "features", "rule_ops", "formats", "ggml", "families",
          "tuning_file", "plan_line", "plan_line_gemv")


def schemas():
    """The fixture and, when ZENDNNL_NATIVE_SCHEMA names one, another dump."""
    out = [SCHEMA]
    path = os.environ.get("ZENDNNL_NATIVE_SCHEMA")
    if path:
        out.append(S.load_schema(path))
    return out


class TestKeys(unittest.TestCase):
    def test_every_key_is_mirrored_at_its_builtin_value(self):
        for s in schemas():
            self.assertEqual([k.name for k in s.keys], list(PL.BUILTIN_PARAMS), s.source)
            for k in s.keys:
                self.assertIn(k.type, S.KEY_TYPES, (s.source, k.name))
                builtin = k.default if k.default is not None else k.auto
                self.assertEqual(PL.BUILTIN_PARAMS[k.name], builtin, (s.source, k.name))
                if k.default is None:
                    self.assertIn(k.name, PL.AUTO_KEYS, (s.source, k.name))

    def test_every_key_is_in_one_table(self):
        # The mirror reads each key of the schema from one table: the core's or one family module's.
        tables = [("core", PL.KEYS)] + [(m.__name__.rsplit(".", 1)[1], m.KEYS) for m in PL.FAMILY_MODULES]
        for s in schemas():
            for k in s.keys:
                self.assertEqual(len([t for t, keys in tables if k.name in keys]), 1, (s.source, k.name))
        self.assertEqual(sorted(k for _, keys in tables for k in keys), sorted(k.name for k in SCHEMA.keys))

    def test_every_key_can_be_searched_where_it_applies(self):
        for s in schemas():
            for k in s.keys:
                served = [p for p in PROBLEMS if k.applies_to(p.dtype)]
                self.assertTrue(served, (s.source, k.name))
                values = [v for p in served for v in C.value_choices(k.name, p, s)]
                self.assertTrue(values, "%s: no search values for %s" % (s.source, k.name))
                for v in values:
                    self.assertIsNone(k.check(v), (s.source, k.name, v))

    def test_scheme_masks(self):
        for s in schemas():
            for k in s.keys:
                self.assertTrue(set(k.int8_schemes) <= set(S.INT8_SCHEMES), (s.source, k.name))
                if k.applies == "bf16":
                    self.assertEqual(k.int8_schemes, [], (s.source, k.name))


class TestNamesAndFeatures(unittest.TestCase):
    def test_match_keys_and_their_names(self):
        for s in schemas():
            mk = s.match_keys
            self.assertEqual(list(mk), list(E.MATCH_NUMERIC) + list(E.MATCH_ENUM) + list(E.MATCH_BOOL), s.source)
            # The filters of an override clause are the match keys.
            self.assertEqual(list(C.FILTER_KEYS), list(mk), s.source)
            self.assertEqual([k for k, v in mk.items() if v == "range"], list(E.MATCH_NUMERIC), s.source)
            self.assertEqual([k for k, v in mk.items() if v == "bool"], list(E.MATCH_BOOL), s.source)
            # The rule feature epilogue is the index of the problem's name in this order.
            self.assertEqual((mk["dtype"], mk["src"], mk["dst"], mk["epilogue"], mk["int8_scheme"]),
                             (list(P.DTYPES), list(P.SRC_TYPES), list(P.DST_TYPES), list(P.EPILOGUES),
                              list(P.INT8_SCHEMES)), s.source)
            self.assertEqual(list(S.WEIGHT_DTYPES), list(P.DTYPES))
            for p in PROBLEMS:
                for k in E.MATCH_NUMERIC + E.MATCH_ENUM + E.MATCH_BOOL:
                    self.assertTrue(hasattr(p, k), k)

    def test_rule_features_and_comparisons(self):
        for s in schemas():
            for p in PROBLEMS:
                self.assertEqual(list(P.rule_features(p, s.uarch, s.hw)), list(s.features), (s.source, p.dtype))
            self.assertEqual(list(s.doc.get("rule_ops", [])), list(R.OPS), s.source)

    def test_the_ids_of_the_ggml_formats(self):
        # The rule feature ggml is the id of a problem's GGML format, which tuning files store: the tuner's ids are
        # those of the dump's ggml block, from 1 in its order, and 0 for every other weight.
        for s in schemas():
            ggml = s.doc.get("ggml", [])
            self.assertEqual({g["name"]: g["id"] for g in ggml}, P.GGML_IDS, s.source)
            self.assertEqual([g["id"] for g in ggml], list(range(1, len(ggml) + 1)), s.source)
            for p in PROBLEMS:
                self.assertEqual(P.rule_features(p, s.uarch, s.hw)["ggml"], float(P.GGML_IDS.get(p.dtype, 0)),
                                 (s.source, p.dtype))

    def test_tuning_file_names(self):
        for s in schemas():
            tf = s.doc.get("tuning_file", {})
            self.assertEqual((tf.get("format"), tf.get("version")), (E.FORMAT, E.VERSION), s.source)
            self.assertEqual(tf.get("versions"), list(E.VERSIONS), s.source)
            self.assertEqual(tf.get("hardware_keys"), list(S.HW_KEYS), s.source)
            self.assertEqual(tf.get("isa"), list(S.ISA_ORDER), s.source)

    def test_the_items_of_a_machine_model(self):
        # One grammar: the tuner's parser (with_overrides), the export's validator (model_items) and
        # the op perf utility's ranges take the items and ranges the library's loader reads, the accel
        # engine's terms among them.
        from op_perf_utility.matmul.calibrate import UARCH_RANGES

        def takes(key, v):
            item = "%s=%s" % (key, "%d" % v if v == int(v) else "%g" % v)
            try:
                S.Uarch(family_l3_cores=None).with_overrides(item)
            except S.SchemaError:
                return False
            return True

        for s in schemas():
            uk = s.doc.get("tuning_file", {}).get("uarch_keys", {})
            self.assertEqual(uk.get("paths"), list(S.DOT_PATHS), s.source)
            self.assertEqual(list(uk.get("path_fields", {})), list(S.MODEL_PATH_FIELDS), s.source)
            self.assertEqual(list(uk.get("memory", {})), list(S.MODEL_MEMORY_KEYS), s.source)
            self.assertEqual(uk.get("hardware"), list(E.MODEL_HW_KEYS), s.source)
            ipc, lat, chains = (uk["path_fields"][f] for f in ("ipc", "lat", "chains"))
            self.assertEqual((ipc["above"], ipc["max"]), (0, S.MODEL_MAX_IPC), s.source)
            self.assertEqual((lat["min"], lat["max"], lat["whole"]), (1, S.MODEL_MAX_LAT, True), s.source)
            self.assertEqual((chains["min"], chains["max"], chains["whole"]), (1, S.MODEL_MAX_CHAINS, True),
                             s.source)
            for k, r in uk["memory"].items():
                self.assertEqual((r["min"], r["max"], r["whole"]), (1, S.MODEL_MAX_CYCLES, True), (s.source, k))
            self.assertEqual(UARCH_RANGES["ipc"][1], ipc["max"])
            self.assertEqual(UARCH_RANGES["lat"], (lat["min"], lat["max"]))
            self.assertEqual(UARCH_RANGES["chains"], (chains["min"], chains["max"]))
            self.assertEqual(UARCH_RANGES["cycles"], (1, S.MODEL_MAX_CYCLES))
            memory = {k: r["min"] for k, r in uk["memory"].items()}
            for p in uk["paths"]:
                for key, good, bad in ((p + "_ipc", (ipc["above"] + 0.01, ipc["max"]),
                                        (ipc["above"], ipc["max"] + 0.5)),
                                       (p + "_lat", (lat["min"], lat["max"]),
                                        (lat["min"] - 1, lat["max"] + 1, lat["min"] + 0.5)),
                                       (p + "_chains", (chains["min"], chains["max"]),
                                        (chains["min"] - 1, chains["max"] + 1, chains["min"] + 0.5))):
                    for v in good:
                        self.assertTrue(takes(key, v), (key, v))
                        E.model_items(dict(memory, **{key: v}))
                    for v in bad:
                        self.assertFalse(takes(key, v), (key, v))
                        with self.assertRaises(ValueError):
                            E.model_items(dict(memory, **{key: v}))
            for k, r in uk["memory"].items():
                for v in (r["min"], r["max"]):
                    self.assertTrue(takes(k, v), (k, v))
                    E.model_items(dict(memory, **{k: v}))
                for v in (r["min"] - 1, r["max"] + 1, r["min"] + 0.5):
                    self.assertFalse(takes(k, v), (k, v))
                    with self.assertRaises(ValueError):
                        E.model_items(dict(memory, **{k: v}))
            # The flags of the machine model, the items of its identity: 0 or 1 each, which leave the source of the
            # rates as it is.
            self.assertEqual(uk.get("flags"), list(S.MODEL_FLAG_KEYS), s.source)
            for k in uk["flags"]:
                for v in (0, 1):
                    self.assertTrue(takes(k, v), (k, v))
                    self.assertIn("%s=%d" % (k, v), E.model_items(dict(memory, **{k: v})))
                    u = S.Uarch(family_l3_cores=None).with_overrides("%s=%d" % (k, v))
                    self.assertEqual((u.has(k), u.dot_source, u.priced), (v == 1, "default", False), (k, v))
                    self.assertEqual(u.flags, frozenset({k} if v else ()), (k, v))
                for v in (-1, 2, 0.5):
                    self.assertFalse(takes(k, v), (k, v))
                    with self.assertRaisesRegex(ValueError, "uarch.%s is not 0 or 1" % k):
                        E.model_items(dict(memory, **{k: v}))
                with self.assertRaisesRegex(ValueError, "uarch.%s is not 0 or 1" % k):
                    E.model_items(dict(memory, **{k: True}))
            # The accel items: a rate per op (accel_<op>_rate) and the other terms of the accel engine.
            accel = uk.get("accel", {})
            self.assertEqual(accel.get("ops"), list(S.ACCEL_OPS), s.source)
            rate = accel["rate"]
            self.assertEqual((rate["above"], rate["max"]), (0, S.MODEL_MAX_IPC), s.source)
            self.assertEqual(list(accel.get("terms", {})), list(S.MODEL_ACCEL_TERMS), s.source)
            for k, r in accel["terms"].items():
                self.assertEqual((r["min"], r["max"], r["whole"]), (1, S.MODEL_ACCEL_TERMS[k], True), (s.source, k))
            self.assertEqual(S.MODEL_ACCEL_KEYS,
                             tuple("accel_%s_rate" % o for o in accel["ops"]) + tuple(accel["terms"]), s.source)
            ranges = [("accel_%s_rate" % o, (rate["above"] + 0.01, rate["max"]), (rate["above"], rate["max"] + 0.5))
                      for o in accel["ops"]]
            ranges += [(k, (r["min"], r["max"]), (r["min"] - 1, r["max"] + 1, r["min"] + 0.5))
                       for k, r in accel["terms"].items()]
            for key, good, bad in ranges:
                for v in good:
                    self.assertTrue(takes(key, v), (key, v))
                    E.model_items(dict(memory, **{key: v}))
                for v in bad:
                    self.assertFalse(takes(key, v), (key, v))
                    with self.assertRaises(ValueError):
                        E.model_items(dict(memory, **{key: v}))

    def test_plan_line_fields(self):
        for s in schemas():
            line = s.doc.get("plan_line", [])
            self.assertEqual(sorted(line), sorted(PL.LOG_LINE_FIELDS), s.source)
            self.assertTrue(set(PL.LOG_PLAN_FIELDS) <= set(line), s.source)

    def test_the_compared_fields_hold_what_the_hooks_write(self):
        # The fields compared with the line (LOG_PLAN_FIELDS) are the core's and the family modules' (LOG_FIELDS)
        # in the line's order; every field plan_log_fields writes is compared, and a module's hooks write the
        # core's fields, its own and those of the modules it builds on.
        own = {kind: m for m in PL.FAMILY_MODULES for kind in m.PLANS}
        self.assertEqual(PL.LOG_PLAN_FIELDS, tuple(f for f in PL.LOG_LINE_FIELDS if f in PL.CORE_LOG_FIELDS
                                                   or any(f in m.LOG_FIELDS for m in PL.FAMILY_MODULES)))
        for p in PROBLEMS + [P.Problem("s8", 8, 4096, 4096, int8_scheme="per_group"), P.Problem("f16", 1, 4096, 4096),
                             P.Problem("s4", 1, 4096, 4096, group=128)]:
            for kind in ("f16", "f16_ph") if p.f16 else (SCHEMA.kind_of(p.dtype),):
                q = replace(PL.builtin_plan(p, UARCH, SCHEMA), kind=kind)
                self.assertLessEqual(set(PL.plan_log_fields(q, p)), set(PL.LOG_PLAN_FIELDS), (p.dtype, p.m, kind))
                module = own[p.families[0]]
                allowed = set(PL.CORE_LOG_FIELDS).union(module.LOG_FIELDS,
                                                        *(own[b].LOG_FIELDS for b in module.BUILDS_ON))
                row = PL.FAMILY[p.families[0]]
                for hook in (row.plan_line_pass, row.plan_line_tile):
                    if hook is not None:
                        out = {}
                        hook(q, p, out)
                        self.assertLessEqual(set(out), allowed, (p.dtype, kind, hook.__name__))

    def test_plan_line_gemv_values(self):
        # The GEMV kernels the line names, and the ones the model gives the problems of
        # every weight type and INT8 scheme at M = 1 (and F16_PH plans of f16 calls).
        for s in schemas():
            self.assertEqual(s.doc.get("plan_line_gemv"), list(PL.GEMV_KINDS), s.source)
            given = set()
            for p in PROBLEMS + [P.Problem("s8", 8, 4096, 4096, int8_scheme="per_group")]:
                for kind in ("f16", "f16_ph") if p.f16 else (s.kind_of(p.dtype),):
                    q = PL.Plan(kind=kind)
                    self.assertEqual(PL.gemv_kind(q, p), "none", (s.source, p.label()))
                    given.add(PL.gemv_kind(replace(q, gemv=True), p.with_m(1)))
                # The built-in plan of M 1 runs on the GEMV kernels, gemv=0 on the tiles.
                one = p.with_m(1)
                self.assertTrue(PL.builtin_plan(one, s.uarch, s).gemv, (s.source, p.label()))
                self.assertFalse(PL.resolve(one, {"gemv": False}, s.uarch, s).plan.gemv, (s.source, p.label()))
            self.assertEqual(given, set(PL.GEMV_KINDS) - {"none"}, s.source)


class TestKernelsAndMachine(unittest.TestCase):
    def test_kernel_kinds(self):
        for s in schemas():
            for c in s.kernels:
                self.assertTrue(c.known, (s.source, c.kind))
                self.assertEqual(c.k_unit, S.KernelCaps.K_UNITS[c.kind], (s.source, c.kind, c.nr))
            # Every weight type plans for kernels of a kind the dump lists.
            for d in P.DTYPES:
                self.assertTrue(s.nr_widths(s.kind_of(d)), (s.source, d))

    def test_uarch_and_hardware_fields(self):
        for s in schemas():
            self.assertTrue(set(S.Uarch.FIELDS) <= set(s.doc.get("uarch", {})), s.source)
            self.assertEqual(set(s.doc.get("hw", {})), set(SCHEMA.doc["hw"]), s.source)
            self.assertTrue(set(s.hw_match) <= set(S.HW_KEYS), s.source)

    def test_another_dump_agrees_with_the_fixture(self):
        if len(schemas()) < 2:
            self.skipTest("ZENDNNL_NATIVE_SCHEMA is not set")
        other = schemas()[1]
        for member in SHARED:
            self.assertEqual(other.doc.get(member), SCHEMA.doc.get(member), member)
        mine = {(c.kind, c.nr, c.schemes): (c.mr_mask, c.max_mr, c.k_unit) for c in SCHEMA.kernels}
        kinds = {c.kind for c in other.kernels}
        for c in other.kernels:
            self.assertEqual(mine.get((c.kind, c.nr, c.schemes)), (c.mr_mask, c.max_mr, c.k_unit), (c.kind, c.nr))
        # A kind the other machine has none of may be the fixture machine's.
        theirs = {(c.kind, c.nr, c.schemes) for c in other.kernels}
        for key in mine:
            self.assertTrue(key in theirs or key[0] not in kinds, key)


if __name__ == "__main__":
    unittest.main()
