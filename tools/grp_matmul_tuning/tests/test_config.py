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
"""The settings table and the config grammar: values, clauses, first-match resolution."""

import dataclasses
import unittest

from grp_matmul_tuning import config as C
from grp_matmul_tuning import settings as S
from grp_matmul_tuning import space as SP
from grp_matmul_tuning.tests.helpers import problem

# kSettings of ntile_flat_parallel_config.cpp: name, scope, lo, hi, integer, choices, built-in text.
LIBRARY_TABLE = [
    ("units", "call", 1, 256, True, (), "2"),
    ("prompt_units", "call", 1, 256, True, (), "6"),
    ("sweep_rows", "call", 1, 1 << 20, True, (), "64"),
    ("unit_order", "call", 0, 0, True, ("auto", "queue", "own"), "auto"),
    ("heavy_light", "call", 0, 0, True, ("off", "on"), "on"),
    ("share_mib", "call", 0, 1 << 20, False, (), "4"),
    ("share_chunks", "call", 1, 1024, True, (), "4"),
    ("share_min_steps", "call", 1, 1024, True, (), "2"),
    ("cost_wei_mult", "call", 0, 1e6, False, (), "16"),
    ("chunk_rows", "call", 0, 1 << 20, True, (), "64"),
    ("l2_frac", "plan", 0.01, 1.0, False, (), "auto"),
    ("subtile_rows", "plan", 1, 1024, True, (), "16"),
    ("u8_src", "plan", 0, 0, True, ("auto", "off", "on"), "auto"),
    ("gather_rows", "limit", 1, 4096, True, (), "16"),
    ("wait_spins", "limit", 0, 1 << 24, True, (), "4096"),
    ("scratch_keep_mib", "limit", 0, 1 << 20, True, (), "1024"),
    ("call_sites", "limit", 1, 1 << 20, True, (), "1024"),
    ("warmed_pools", "limit", 1, 1 << 20, True, (), "4096"),
]


class TestSettings(unittest.TestCase):
    def test_the_table_is_the_library_s(self):
        got = [(s.name, s.scope, s.lo, s.hi, s.integer, s.choices, s.builtin_text) for s in S.SETTINGS]
        self.assertEqual(got, [(n, sc, lo, hi, i, ch, b) for n, sc, lo, hi, i, ch, b in LIBRARY_TABLE])
        for s in S.SETTINGS:
            self.assertIsNone(s.check(s.builtin), s.name)
            if s.builtin_text != "auto" or s.choices:
                self.assertEqual(s.format(s.builtin), s.builtin_text, s.name)
        self.assertEqual(S.BY_NAME["u8_src"].dtypes, ("s8",))

    def test_values_are_written_as_the_library_writes_them(self):
        f = {k: S.BY_NAME[k].format for k in S.BY_NAME}
        self.assertEqual(f["cost_wei_mult"](16.0), "16")
        self.assertEqual(f["cost_wei_mult"](1e6), "1e+06")
        self.assertEqual(f["l2_frac"](0.65), "0.65")
        self.assertEqual(f["share_mib"](0.0), "0")
        self.assertEqual(f["units"](3), "3")
        self.assertEqual(f["unit_order"]("own"), "own")

    def test_values_the_library_refuses(self):
        s = S.BY_NAME
        for name, text in [("units", "3.5"), ("units", "0"), ("units", "257"), ("units", "nan"), ("units", "0x10"),
                           ("units", ""), ("units", "auto"), ("l2_frac", "0.001"), ("cost_wei_mult", "inf"),
                           ("heavy_light", "true"), ("unit_order", "Own"), ("share_mib", "-1")]:
            with self.assertRaises(ValueError, msg="%s=%s" % (name, text)):
                s[name].parse(text)
        self.assertEqual(s["units"].parse("1e2"), 100)
        self.assertEqual(s["units"].parse("3.0"), 3)
        self.assertEqual(s["l2_frac"].parse(".5"), 0.5)

    def test_settings_text_round_trip(self):
        cfg = S.parse_settings("cost_wei_mult=32, units=3,l2_frac=0.65")
        self.assertEqual(list(cfg), ["units", "cost_wei_mult", "l2_frac"])
        self.assertEqual(S.format_settings(cfg), "units=3,cost_wei_mult=32,l2_frac=0.65")
        self.assertEqual(S.parse_settings(S.format_settings(cfg)), cfg)
        for bad in ("units", "units=3,units=4", "nosuch=1"):
            with self.assertRaises(ValueError):
                S.parse_settings(bad)


class TestClauses(unittest.TestCase):
    def test_format_and_parse_round_trip(self):
        texts = [
            "units=3",
            "phase=decode,dtype=s8:units=3,share_chunks=8",
            "phase=prompt,dtype=bf16,api=routed,act=gelu,e=128,topk=8,h=2816,i=704,threads=32:prompt_units=8",
            "dtype=s8:l2_frac=0.65,u8_src=on",
            "e=64-128,tokens=1-32,max_rows=0-64:cost_wei_mult=32",
            "wait_spins=0",
        ]
        for t in texts:
            c = C.parse_clause(t)
            self.assertEqual(C.format_clause(c), t)
            self.assertIsNone(C.check_clause(c))
        clauses, warnings = C.parse_config(" ; ".join(texts) + ";")
        self.assertEqual([C.format_clause(c) for c in clauses], texts)
        self.assertEqual(warnings, [])
        self.assertEqual(C.format_config(clauses), ";".join(texts))

    def test_a_bad_clause_is_dropped_with_the_library_s_reason(self):
        cases = [
            ("phase=decode:l2_frac=0.5", "l2_frac is a plan setting and takes no phase filter"),
            ("e=128:subtile_rows=8", "subtile_rows is a plan setting and takes no shape filter"),
            ("act=silu:l2_frac=0.5", "takes no shape filter"),
            ("dtype=bf16:u8_src=on", "u8_src takes only the dtypes with u8-source kernels (s8)"),
            ("dtype=s8:wait_spins=0", "wait_spins is a process limit and takes no filter"),
            ("phase=decode,units=3", "unknown setting 'phase'"),
            ("ep=silu:units=3", "unknown filter 'ep'"),
            ("phase=both:units=3", "filter phase takes no 'both'"),
            ("phase=decode,phase=prompt:units=3", "filter phase given twice"),
            ("e=1-2,e=3:units=3", "filter e given twice"),
            ("e=5-3:units=3", "filter e takes no '5-3'"),
            ("e=64-:units=3", "filter e takes no '64-'"),
            ("e=1073741824:units=3", "filter e takes no '1073741824'"),
            ("phase=decode,:units=3", "filter '' has no '='"),
            ("phase=decode:", "no settings"),
            ("units=3,", "setting '' has no '='"),
            ("units=3,units=4", "units given twice"),
            ("unknown=1", "unknown setting 'unknown'"),
            ("units=0", "units takes no '0'"),
        ]
        for text, why in cases:
            clauses, warnings = C.parse_config("share_chunks=8;" + text)
            self.assertEqual(len(clauses), 1, text)
            self.assertEqual(len(warnings), 1, text)
            self.assertIn("dropped clause '%s'" % text, warnings[0])
            self.assertTrue(warnings[0].endswith(why), "%s: %s" % (text, warnings[0]))

    def test_the_first_clause_that_sets_a_setting_wins(self):
        clauses, _ = C.parse_config("phase=prompt:units=6;units=3,share_chunks=8;units=4,cost_wei_mult=8")
        call = C.Call(phase="decode", dtype="s8")
        values, given = C.resolve_call(clauses, call)
        self.assertEqual((values["units"], values["share_chunks"], values["cost_wei_mult"]), (3, 8, 8.0))
        self.assertEqual(given, ("units", "share_chunks", "cost_wei_mult"))
        self.assertEqual(C.describe_call_settings(values, given), "units=3,share_chunks=8,cost_wei_mult=8")
        values, given = C.resolve_call(clauses, C.Call(phase="prompt", dtype="s8"))
        self.assertEqual(values["units"], 6)
        self.assertEqual(C.describe_call_settings(*C.resolve_call([], call)), "-")

    def test_shape_filters_take_a_value_or_a_range(self):
        c = C.parse_clause("e=64-128,max_rows=7,act=silu:units=3")
        self.assertTrue(C.holds(c, C.Call(phase="decode", dtype="s8", act="silu", e=100, max_rows=7)))
        self.assertFalse(C.holds(c, C.Call(phase="decode", dtype="s8", act="silu", e=129, max_rows=7)))
        self.assertFalse(C.holds(c, C.Call(phase="decode", dtype="s8", act="gelu", e=100, max_rows=7)))
        self.assertTrue(c.has_shape)
        self.assertTrue(C.parse_clause("act=none:units=3").has_shape)
        self.assertFalse(C.parse_clause("dtype=s8,api=grouped:units=3").has_shape)

    def test_plan_settings_and_limits_resolve_without_call_filters(self):
        clauses, warnings = C.parse_config(
            "dtype=s8:l2_frac=0.65;l2_frac=0.5,subtile_rows=32;api=grouped:subtile_rows=8;wait_spins=100;"
            "dtype=s8,phase=decode:units=3")
        self.assertEqual(warnings, [])
        s8, given = C.resolve_plan(clauses, "s8")
        self.assertEqual((s8["l2_frac"], s8["subtile_rows"], s8["u8_src"]), (0.65, 32, "auto"))
        self.assertEqual(given, ("l2_frac", "subtile_rows"))
        self.assertEqual(C.resolve_plan(clauses, "bf16", "grouped")[0]["subtile_rows"], 32)
        self.assertEqual(C.resolve_plan(clauses, "bf16")[0]["l2_frac"], 0.5)
        self.assertEqual(C.resolve_limits(clauses)["wait_spins"], 100)
        self.assertEqual(C.resolve_limits(clauses)["gather_rows"], 16)

    def test_a_candidate_runs_as_a_call_clause_and_a_plan_clause(self):
        p = problem(dtype="s8", phase="prompt")
        env = SP.env(p, {"prompt_units": 8, "l2_frac": 0.65, "u8_src": "on"})
        self.assertEqual(env, "phase=prompt,dtype=s8,act=silu,e=64,topk=6,h=1536,i=512,threads=32:prompt_units=8;"
                              "dtype=s8:l2_frac=0.65,u8_src=on")
        clauses, warnings = C.parse_config(env)
        self.assertEqual(warnings, [])
        self.assertEqual(SP.env(p, {}), "")
        self.assertNotIn("threads", SP.env(p, {"units": 3}, threads=False))
        self.assertIn("api=routed", SP.env(p, {"units": 3}, api="routed"))
        values, given = C.resolve_call(clauses, p.call())
        self.assertEqual((values["prompt_units"], given), (8, ("prompt_units",)))
        self.assertEqual(C.resolve_call(clauses, dataclasses.replace(p.call(), phase="decode"))[1], ())


if __name__ == "__main__":
    unittest.main()
