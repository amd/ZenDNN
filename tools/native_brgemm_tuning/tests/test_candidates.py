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
"""Candidates: override formatting, static checks, the bits filter, legality, de-duplication."""

import copy
import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import DESIGN, NEWER, NO_BLOCKS, NO_NB, OLDER, RULES_OFF, SCHEMA, UARCH  # noqa: E402

from native_brgemm_tuning import candidates as C  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning import schema as schema_mod  # noqa: E402

# The fixture's build as one whose dump states no family's row groups of any team: BF16's alone take them, with
# its rules (plan.any_team_family).
UNSTATED = schema_mod.Schema(dict(SCHEMA.doc, families=[{k: v for k, v in f.items() if k != "row_groups_any_team"}
                                                        for f in SCHEMA.doc["families"]]),
                             SCHEMA.source + " without the families' row groups of any team")
from native_brgemm_tuning.plan import slab_tile_width, validate_plan  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402

PROBLEMS = [Problem("bf16", 1, 4096, 4096), Problem("bf16", 16, 6144, 4096), Problem("bf16", 2048, 3840, 4096),
            Problem("s8", 8, 28672, 4096), Problem("s8", 512, 4096, 14336)]
# The switches and constants of the rules both dtypes read.
RULE_KEYS = ["makespan", "min_gain_pct", "idle_pct", "decode_m", "l1_pass", "l1_pct", "l1_pass_max_mb",
             "traffic_groups", "blocks"]


class TestOverrideText(unittest.TestCase):
    def test_settings_in_schema_order(self):
        cfg = {"int8_cw": [16, 32], "mb": 24, "row_split": False, "nr": 16, "schedule": "row_groups"}
        self.assertEqual(C.format_settings(cfg, SCHEMA), "nr=16,mb=24,schedule=row_groups,row_split=0,int8_cw=32/16")
        self.assertEqual(C.format_settings({}, SCHEMA), "")

    def test_round_trip_every_type(self):
        cfg = {"nr": 16, "kc": 1024, "schedule": "slice", "traversal": "n_inner", "row_split": False,
               "kc_split": "equal", "int8_cw": [16], "direct_store": False, "bf16_copy_par_min": 1 << 40}
        text = C.format_settings(cfg, SCHEMA)
        self.assertEqual(C.parse_settings(text, SCHEMA), cfg)
        self.assertEqual(C.parse_settings(" NR = 16 , Row_Split=off ", SCHEMA), {"nr": 16, "row_split": False})

    def test_bad_settings(self):
        for text in ("nr=24", "foo=1", "nr16", "schedule=slice,col_groups=4", "schedule=row_groups,col_groups=0",
                     "int8_cw=32", "min_pass_k=255", "int8_kc=6", "mb=0", "nr=256", "int8_cw=64/32/16",
                     "int8_mr_wide=4"):
            with self.assertRaises(ValueError, msg=text):
                C.parse_settings(text, SCHEMA)

    def test_clauses(self):
        p = Problem("s8", 1, 4096, 4096)
        text = C.format_override([(C.problem_filters(p), "nr=16,int8_mr=8"), ("", "mb=4")])
        self.assertEqual(text, "dtype=s8,m=1,n=4096,k=4096,threads=32:nr=16,int8_mr=8;mb=4")
        parsed = C.parse_override(text, SCHEMA)
        self.assertEqual(parsed[0], ({"dtype": "s8", "m": "1", "n": "4096", "k": "4096", "threads": "32"},
                                     {"nr": 16, "int8_mr": 8}))
        self.assertEqual(parsed[1], ({}, {"mb": 4}))
        self.assertEqual(C.problem_filters(p, 1, 16), "dtype=s8,m=1-16,n=4096,k=4096,threads=32")
        self.assertEqual(C.problem_filters(p, 513, None), "dtype=s8,m=513-,n=4096,k=4096,threads=32")
        # A call of N not a multiple of 32 matches n on its padded width.
        self.assertEqual(C.problem_filters(Problem("bf16", 8, 4113, 4096)), "dtype=bf16,m=8,n=4128,k=4096,threads=32")
        # Every match key of the library is a filter, the INT8 scheme among them.
        text = "dtype=s8,int8_scheme=per_channel:nr=16"
        self.assertEqual(C.parse_override(text, SCHEMA), [({"dtype": "s8", "int8_scheme": "per_channel"}, {"nr": 16})])
        self.assertEqual(C.format_override([("dtype=s8,int8_scheme=per_channel", "nr=16")]), text)
        with self.assertRaises(ValueError):
            C.format_override([("m=%d" % i, "nr=16") for i in range(C.MAX_CLAUSES + 1)])


class TestSpace(unittest.TestCase):
    def test_default_keys_keep_the_bits(self):
        s8 = C.search_keys(SCHEMA, "s8")
        self.assertNotIn("bias_in_dequant", s8)
        self.assertNotIn("kc", s8)
        self.assertIn("int8_cw", s8)
        self.assertIn("bias_in_dequant", C.search_keys(SCHEMA, "s8", allow_bit_changing=True))
        bf = C.search_keys(SCHEMA, "bf16")
        self.assertIn("kc", bf)
        self.assertFalse([k for k in bf if k.startswith("int8")])
        p = Problem("s8", 8, 4096, 4096)
        with self.assertRaises(ValueError):
            C.Space(p, SCHEMA, UARCH, ["bias_in_dequant"])
        self.assertIsNone(C.Space(p, SCHEMA, UARCH).make({"bias_in_dequant": False}))
        allowed = C.Space(p, SCHEMA, UARCH, allow_bit_changing=True)
        self.assertIsNotNone(allowed.make({"bias_in_dequant": False}))

    def test_every_candidate_is_legal(self):
        for p in PROBLEMS:
            sp = C.Space(p, SCHEMA, UARCH)
            kind = SCHEMA.kind_of(p.dtype)
            # An M = 1 call runs on the GEMV kernels: their keys alone, which no other M searches.
            self.assertEqual(p.m == 1, set(sp.keys) == set(PL.GEMV_KEYS), p)
            self.assertFalse(p.m > 1 and set(sp.keys) & set(PL.GEMV_KEYS), p)
            if p.m > 1:
                self.assertTrue(all(w <= p.pack_nr or slab_tile_width(kind, w, p.pack_nr)
                                    or (kind == "f16_ph" and w == 64) for w in sp.choices["nr"]))
                self.assertTrue(all(1 <= v <= p.m for v in sp.choices["mb"]))
            for c in itertools.islice(sp.iter_grid(2), 600):
                self.assertIsNone(C.check_config(c.config, SCHEMA), c)
                self.assertIsNone(validate_plan(c.plan, p, SCHEMA), c)
                self.assertTrue(all(SCHEMA.key(k).same_bits(p.dtype) for k in c.config), c)
                self.assertEqual(sp.from_text(c.text).sig, c.sig)

    def test_illegal_configs_are_dropped(self):
        b = C.Space(Problem("bf16", 8, 256, 4096), SCHEMA, UARCH)  # nr narrows to 16: 6-row kernels only
        self.assertIsNone(b.make({"tile_rows": 8}))
        self.assertIsNone(C.Space(Problem("s8", 8, 192, 4096), SCHEMA, UARCH).make({"nr": 128}))  # N 1.5 tiles
        self.assertIsNotNone(C.Space(Problem("s8", 8, 256, 4096), SCHEMA, UARCH).make({"nr": 128}))
        narrow = C.Space(Problem("bf16", 8, 256, 4096, pack_nr=16), SCHEMA, UARCH)
        self.assertIsNone(narrow.make({"nr": 32}))  # wider than pack_nr
        self.assertIsNone(b.make({"schedule": "slice", "col_groups": 2}))
        self.assertIsNotNone(b.make({"tile_rows": 4}))

    def test_keys_of_another_int8_scheme_are_not_searched(self):
        p = Problem("s4", 16, 4096, 4096, group=128)
        sp = C.Space(p, SCHEMA, UARCH, ["int8_kc", "int4_l1_pct", "int8_mr", "bias_in_dequant"],
                     allow_bit_changing=True)
        self.assertEqual(sp.keys, ["int4_l1_pct", "int8_mr"])
        self.assertIn("int8_kc", C.Space(Problem("s8", 16, 4096, 4096), SCHEMA, UARCH, ["int8_kc"]).keys)

    def test_int4_l1_pct_search_reaches_both_shares_of_the_rule(self):
        # An s4 decode plan takes half of L1 (8 MiB over 32 threads' L2, 32 rows of source) or 125 percent
        # (the source rows of M 128 at K 14336 exceed L2; 56 MiB exceeds the threads' L2): the search tries
        # the share the built-in plan does not take, and the L2 share.
        half, wide = UARCH.l1d_bytes * 50 // 100, UARCH.l1d_bytes * 125 // 100
        for n, k, m, builtin in ((4096, 4096, 32, half), (4096, 14336, 128, wide), (28672, 4096, 32, wide)):
            p = Problem("s4", m, n, k, threads=32, group=128, scale_bytes=2)
            sp = C.Space(p, SCHEMA, UARCH, keys=["int4_l1_pct"])
            self.assertEqual(sp.default.plan.int8_pass_budget, builtin, p)
            budgets = {c.plan.int8_pass_budget for c in C.unique(sp.iter_grid(1), sp)}
            self.assertNotIn(builtin, budgets, p)
            self.assertIn(half if builtin == wide else wide, budgets, p)
            self.assertIn(UARCH.l2_bytes * 50 // 100, budgets, p)

    def test_canonical_drops_built_in_values_and_other_dtypes(self):
        sp = C.Space(Problem("bf16", 64, 4096, 4096), SCHEMA, UARCH)
        c = sp.make({"tile_rows": 6, "nr": 16, "int8_mr": 4, "schedule": "auto"})
        self.assertEqual(c.config, {"nr": 16})
        self.assertIs(sp.make({"tile_rows": 6}), sp.default)

    def test_dedup_by_plan(self):
        for p in PROBLEMS:
            sp = C.Space(p, SCHEMA, UARCH)
            level1 = list(sp.iter_grid(1))
            uniq = C.unique(level1, sp)
            sigs = [c.sig for c in uniq]
            self.assertEqual(len(sigs), len(set(sigs)))
            self.assertNotIn(sp.default.sig, sigs)
            self.assertLess(len(uniq), len(level1), p)
        sp = C.Space(Problem("bf16", 1, 4096, 4096), SCHEMA, UARCH)
        texts = [c.text for c in C.unique(sp.iter_grid(1), sp)]
        # M = 1, on the GEMV kernels of a 32 MiB layout: 32 threads' shares above half of L2 take the
        # rule's 2 blocks, and no searched percent of L2 holds the layout, which stays on the team.
        self.assertEqual(texts, ["gemv=0", "gemv_blocks=1", "gemv_blocks=3", "gemv_blocks=4"])
        tiles = C.Space(Problem("bf16", 1, 4096, 4096), SCHEMA, UARCH, ["nr", "block_rows"])
        texts = [c.text for c in C.unique(tiles.iter_grid(1), tiles)]
        self.assertNotIn("block_rows=96", texts)  # M=1: the block is one row either way
        self.assertIn("nr=16", texts)
        # A small layout runs on the calling thread unless a percent of none takes it; its float
        # route's share fits half of L2 (4 blocks per call).
        small = C.Space(Problem("bf16", 1, 512, 256), SCHEMA, UARCH)
        self.assertEqual((small.default.plan.gemv_threads, small.default.plan.gemv_call_blocks), (1, 4))
        texts = [c.text for c in C.unique(small.iter_grid(1), small)]
        self.assertIn("gemv_one_thread_pct=0", texts)
        self.assertNotIn("gemv_one_thread_pct=50", texts)
        self.assertNotIn("gemv_blocks=4", texts)
        self.assertEqual(small.make({"gemv_one_thread_pct": 0}).plan.gemv_threads, 16)
        # An INT8 route takes at most 2 blocks per call.
        s8 = C.Space(Problem("s8", 1, 4096, 4096), SCHEMA, UARCH)
        self.assertEqual([c.text for c in C.unique(s8.iter_grid(1), s8)], ["gemv=0", "gemv_blocks=1"])
        # A gated call whose halves pair as whole blocks reads them two at a time: 1 and 3 are the
        # built-in 2, and 4 is the one other count.
        gated = C.Space(Problem("bf16", 1, 28672, 4096, epilogue="gated"), SCHEMA, UARCH)
        self.assertEqual([c.text for c in C.unique(gated.iter_grid(1), gated)], ["gemv=0", "gemv_blocks=4"])
        # A thread of two units reads them in one call whatever more the pin allows: of the pins only 1
        # is another schedule than the built-in 4.
        two = C.Space(Problem("bf16", 1, 2048, 4096), SCHEMA, UARCH)
        self.assertEqual([c.text for c in C.unique(two.iter_grid(1), two)], ["gemv=0", "gemv_blocks=1"])

    def test_neighbors_and_sampling(self):
        sp = C.Space(Problem("s8", 64, 4096, 4096), SCHEMA, UARCH)
        c = sp.make({"nr": 16, "int8_mr": 8})
        for n in sp.neighbors(c):
            changed = [k for k in set(n.config) | set(c.config) if n.config.get(k) != c.config.get(k)]
            self.assertEqual(len(changed), 1, n)
        a = [x.text for x in (sp.sample(random.Random(5)) for _ in range(30)) if x]
        b = [x.text for x in (sp.sample(random.Random(5)) for _ in range(30)) if x]
        self.assertEqual(a, b)

    def test_keep_threads(self):
        p = Problem("bf16", 8, 1536, 4096)  # 48 tiles of 32 columns: all 32 threads
        free = C.Space(p, SCHEMA, UARCH, ["nr", "threads_cap", "min_tiles_per_thread", "tall_rows"])
        kept = C.Space(p, SCHEMA, UARCH, ["nr", "threads_cap", "min_tiles_per_thread", "tall_rows"],
                       keep_threads=True)
        everything = C.unique(free.iter_grid(1), free)
        self.assertTrue(any(c.plan.threads < 32 for c in everything))
        texts = [c.text for c in C.unique(kept.iter_grid(1), kept)]
        self.assertEqual(texts, [c.text for c in everything if c.plan.threads == 32])
        self.assertIn("nr=16", texts)
        self.assertNotIn("nr=128", texts)  # 12 tiles
        self.assertIsNone(kept.make({"threads_cap": 16}))

    def test_keep_threads_at_m1(self):
        # An M = 1 call runs on the threads of its GEMV kernels, of its tiles, or on the calling
        # thread: the 1 MiB layout of N 512, K 1024 on 16 threads keeps out the calling thread
        # (100 percent of L2), on either kernels, and a cap of 8; the quarter-MiB layout of K 256,
        # on the calling thread, takes a team.
        big = C.Space(Problem("bf16", 1, 512, 1024), SCHEMA, UARCH, keep_threads=True)
        self.assertEqual((big.default.plan.one_thread, big.default.plan.gemv_threads), (False, 16))
        for cfg in ({"gemv_one_thread_pct": 100}, {"gemv": False, "gemv_one_thread_pct": 100}, {"threads_cap": 8}):
            self.assertIsNone(big.make(cfg), cfg)
        self.assertIsNotNone(big.make({"gemv": False}))
        small = C.Space(Problem("bf16", 1, 512, 256), SCHEMA, UARCH, keep_threads=True)
        self.assertEqual(small.default.plan.gemv_threads, 1)
        self.assertEqual(small.make({"gemv_one_thread_pct": 0}).plan.gemv_threads, 16)

    def test_value_overrides(self):
        vals = C.parse_values(["mb=8|16", "int8_cw=32/16|16"], SCHEMA)
        self.assertEqual(vals, {"mb": [8, 16], "int8_cw": [[32, 16], [16]]})
        sp = C.Space(Problem("s8", 64, 4096, 4096), SCHEMA, UARCH, ["mb", "int8_cw"], vals)
        self.assertEqual(sp.choices["mb"], [8, 16])
        self.assertEqual(sp.size(), 9)
        with self.assertRaises(ValueError):
            C.parse_values(["nr=24"], SCHEMA)


class TestRuleSpace(unittest.TestCase):
    def test_rule_keys_are_tuning_dimensions(self):
        for dtype in ("bf16", "s8"):
            keys = C.search_keys(SCHEMA, dtype)
            self.assertLessEqual(set(RULE_KEYS), set(keys), dtype)
            older = C.search_keys(DESIGN, dtype)
            self.assertFalse(set(RULE_KEYS) & set(older), dtype)
        self.assertNotIn("min_pass_k", C.search_keys(DESIGN, "s8"))
        p = Problem("s8", 32, 4096, 4096)
        sp = C.Space(p, SCHEMA, UARCH)
        # Each rule switch at the value other than its default: the rule off.
        self.assertEqual([sp.choices[k] for k in ("makespan", "l1_pass", "traffic_groups", "blocks")], [[0]] * 4)
        self.assertEqual(sp.choices["decode_m"], [0, 32])
        self.assertEqual(sp.choices["min_pass_k"], [128, 512, 1024])
        self.assertEqual(C.Space(Problem("s8", 128, 4096, 4096), SCHEMA, UARCH).choices["decode_m"], [0])
        for k in RULE_KEYS:
            self.assertTrue(all(SCHEMA.key(k).check(v) is None for v in sp.choices[k]), k)

    def test_candidates_of_rules_off(self):
        p = Problem("bf16", 32, 4096, 4096)
        sp = C.Space(p, SCHEMA, UARCH)
        off_cfg = C.parse_settings(RULES_OFF, SCHEMA)
        off = sp.make(off_cfg)
        self.assertEqual((off.plan.kc, sp.default.plan.kc), (4096, 512))
        self.assertIs(sp.make(C.parse_settings(RULES_OFF.replace("=0", "=1"), SCHEMA)), sp.default)
        # A rule off, or a constant of a rule that is off: the plan without the rule.
        for cfg in ({"l1_pass": 0}, {"makespan": 0, "l1_pass": 0, "traffic_groups": 0},
                    dict(off_cfg, l1_pct=50), dict(off_cfg, decode_m=0)):
            self.assertEqual(sp.make(cfg).sig, off.sig, cfg)
        tuned = sp.make({"l1_pct": 50})
        self.assertEqual((tuned.text, tuned.plan.kc), ("l1_pct=50", 274))
        self.assertIs(sp.make({"l1_pass": 1}), sp.default)
        self.assertEqual(sp.from_text("l1_pct=50,l1_pass=0").text, "l1_pass=0,l1_pct=50")
        uniq = C.unique(sp.iter_grid(1), sp)
        self.assertIn(off.sig, [c.sig for c in uniq])  # first as kc=4096, the same plan
        self.assertIn("l1_pct=50", [c.text for c in uniq])

    def test_every_rule_candidate_is_legal(self):
        for s in (SCHEMA, OLDER):
            for p in PROBLEMS + [Problem("bf16", 128, 1536, 4096), Problem("bf16", 1031, 96, 5120)]:
                sp = C.Space(p, s, s.uarch, [k for k in C.search_keys(s, p.dtype) if k in RULE_KEYS + ["nr", "mr"]])
                n = 0
                for c in sp.iter_grid(2):
                    self.assertIsNone(validate_plan(c.plan, p, s), c)
                    self.assertTrue(all(s.key(k).same_bits(p.dtype) for k in c.config), c)
                    n += 1
                self.assertGreater(n, 100, (s.source, p))


class TestBlocksSpace(unittest.TestCase):
    def test_compute_values_around_the_machine(self):
        # Half, the same and double the path's dot products a cycle, the model's step floor (0),
        # its latency and one either side, on each problem's path; the built-in values (0 and 6)
        # are not choices.
        b, s = Problem("bf16", 64, 4096, 4096), Problem("s8", 64, 4096, 4096)
        self.assertEqual(C.value_choices("cm_fma_pipes", s, SCHEMA), [1, 2, 4])
        self.assertEqual(C.value_choices("cm_fma_lat", s, SCHEMA), [0, 5, 7])
        self.assertEqual(C.value_choices("cm_fma_lat", b, SCHEMA), [0, 5, 7])
        quad = copy.copy(SCHEMA)
        quad.uarch = SCHEMA.uarch.with_overrides("int8_ipc=3.8,int8_lat=4")
        self.assertEqual(C.value_choices("cm_fma_pipes", s, quad), [2, 4, 8])
        self.assertEqual(C.value_choices("cm_fma_pipes", b, quad), [1, 2, 4])
        self.assertEqual(C.value_choices("cm_fma_lat", s, quad), [0, 3, 4, 5])

    def test_values(self):
        b, s = Problem("bf16", 4096, 4096, 14336), Problem("s8", 4096, 4096, 4096)
        self.assertEqual(C.value_choices("schedule", b, SCHEMA), ["slice", "row_groups", "blocks"])
        self.assertEqual(C.value_choices("schedule", b, NO_BLOCKS), ["slice", "row_groups"])
        self.assertEqual([C.value_choices(k, b, SCHEMA) for k in ("nb", "unit_tiles", "blocks")],
                         [[64, 128, 256], [2, 4], [0]])
        # The search takes the unit as nb, its columns, where the schema has nb, else as unit_tiles;
        # unit_tiles only when asked for.
        for dtype in ("bf16", "s8"):
            self.assertIn("nb", C.search_keys(SCHEMA, dtype))
            self.assertNotIn("unit_tiles", C.search_keys(SCHEMA, dtype))
            self.assertEqual(C.search_keys(SCHEMA, dtype, include=["unit_tiles"]), ["unit_tiles"])
            self.assertIn("unit_tiles", C.search_keys(NO_NB, dtype))
            self.assertFalse({"nb", "unit_tiles"} & set(C.search_keys(NO_BLOCKS, dtype)))
        for key, dtype, other in (("bf16_blocks_min_m", "bf16", "s8"), ("int8_blocks_min_m", "s8", "bf16")):
            self.assertEqual(C.value_choices(key, b if dtype == "bf16" else s, SCHEMA), [1], key)
            self.assertIn(key, C.search_keys(SCHEMA, dtype))
            self.assertNotIn(key, C.search_keys(SCHEMA, other))
            self.assertNotIn(key, C.search_keys(NO_BLOCKS, dtype))
        self.assertIsNotNone(C.check_config({"schedule": "blocks", "col_groups": 0}, SCHEMA))
        # Where the rule takes the call, schedule=blocks is the built-in plan and blocks=0 the slice.
        for p in (b, s):
            sp = C.Space(p, SCHEMA, UARCH, ["schedule", "unit_tiles", "blocks"])
            self.assertEqual(sp.default.plan.unit_tiles, 1)
            got = [(c.text, c.plan.unit_tiles) for c in C.unique(sp.iter_grid(2), sp)]
            self.assertEqual(got, [("schedule=slice", 0), ("schedule=row_groups", 0), ("unit_tiles=2", 2),
                                   ("unit_tiles=4", 4)], p)
            # Units of 64, 128 and 256 columns at the plan's 32-column tiles.
            sp = C.Space(p, SCHEMA, UARCH, ["schedule", "nb", "blocks"])
            got = [(c.text, c.plan.unit_tiles) for c in C.unique(sp.iter_grid(2), sp)]
            self.assertEqual(got, [("schedule=slice", 0), ("schedule=row_groups", 0), ("nb=64", 2), ("nb=128", 4),
                                   ("nb=256", 8)], p)

    def test_every_candidate_is_legal(self):
        keys = ["schedule", "nb", "unit_tiles", "blocks", "bf16_blocks_min_m", "int8_blocks_min_m", "col_groups",
                "nr", "mb", "domain_threads"]
        for p in PROBLEMS + [Problem("bf16", 4096, 4096, 14336), Problem("bf16", 1024, 64, 9216)]:
            sp = C.Space(p, SCHEMA, UARCH, [k for k in keys if SCHEMA.key(k).applies_to(p.dtype)])
            blocks = 0
            for c in sp.iter_grid(2):
                self.assertIsNone(validate_plan(c.plan, p, SCHEMA), c)
                blocks += c.plan.unit_tiles > 0
            self.assertGreater(blocks, 10, p)


class TestTeamValues(unittest.TestCase):
    """The values of the schedule keys come from the team and the L3 domain of the machine the plan uses."""

    TEAMS = (1, 2, 7, 24, 30, 31, 32, 33, 64, 256)
    DOMAINS = (4, 6, 7, 8, 12, 16, 32)
    KEYS = ("col_groups", "threads_cap", "domain_threads", "mb")

    @staticmethod
    def machine(domain):
        return schema_mod.Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1,
                                num_cores=256, l3_domain_cores=domain)

    def test_values_of_any_team_and_domain(self):
        for t, dt in itertools.product(self.TEAMS, self.DOMAINS):
            u = self.machine(dt)
            for dtype in ("bf16", "s8"):
                p = Problem(dtype, 64, 4096, 4096, threads=t)
                v = {k: C.value_choices(k, p, SCHEMA, u) for k in self.KEYS}
                where = (dtype, t, dt)
                for k, vals in v.items():
                    self.assertEqual(vals, sorted(vals), where + (k,))
                    self.assertLessEqual(len(vals), C.MAX_TEAM_VALUES + 1, where + (k,))
                groups = v["col_groups"]
                self.assertEqual(groups[0], 0, where)
                self.assertTrue(all(1 <= g <= t for g in groups[1:]), where)
                self.assertLessEqual({1, t} | ({dt, t // dt} if t % dt == 0 else set()), set(groups), where)
                # The row groups of any team, of every family where the schema states them: whole numbers next
                # to the domain, the team's domains and its half; of BF16 alone where it states none.
                near = {g for x in (dt, t / dt, t / 2) for g in range(1, t + 1) if abs(g - x) <= 1 and t % g}
                self.assertEqual({g for g in groups[1:] if t % g}, near, where)
                unstated = C.value_choices("col_groups", p, UNSTATED, u)
                self.assertEqual({g for g in unstated[1:] if t % g}, near if dtype == "bf16" else set(), where)
                self.assertTrue(all(1 <= c < t for c in v["threads_cap"]), where)
                self.assertLessEqual({c for c in (t // 4, t // 2, 3 * t // 4, (t - 1) // dt * dt) if 1 <= c < t},
                                     set(v["threads_cap"]), where)
                self.assertTrue(all(c in (t // 4, t // 2, 3 * t // 4) or c % dt == 0 for c in v["threads_cap"]),
                                where)
                self.assertEqual(v["domain_threads"], sorted({x for x in (dt // 2, dt, 2 * dt, t) if 1 <= x <= t}),
                                 where)
                self.assertTrue(all(1 <= mb <= p.m for mb in v["mb"]), where)

    def test_32_threads_on_8_core_domains(self):
        # The values of a team of 32 on L3 domains of 8 cores, the row groups next to the domain, the team's
        # domains and its half (of BF16 alone in a build that states none of the families'), and the M blocks of
        # whole rounds of column tiles not a multiple of the team.
        u = self.machine(8)
        s8, bf16 = Problem("s8", 64, 4096, 4096), Problem("bf16", 64, 4096, 4096)
        for p in (s8, bf16):
            self.assertEqual(C.value_choices("threads_cap", p, SCHEMA, u), [8, 16, 24])
            self.assertEqual(C.value_choices("domain_threads", p, SCHEMA, u), [4, 8, 16, 32])
            self.assertEqual(C.value_choices("mb", p, SCHEMA, u), [6, 12, 18, 24, 36, 48, 64])
        for p in (s8, bf16):
            self.assertEqual(C.value_choices("col_groups", p, SCHEMA, u), [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32])
        self.assertEqual(C.value_choices("col_groups", s8, UNSTATED, u), [0, 1, 2, 4, 8, 16, 32])
        self.assertEqual(C.value_choices("col_groups", bf16, UNSTATED, u),
                         [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32])
        # A dump without formats and families, of a build without row groups of any team (the design's): none.
        for p in (s8, bf16):
            self.assertEqual(C.value_choices("col_groups", p, DESIGN, u), [0, 1, 2, 4, 8, 16, 32])
        # 48 column tiles: 2, 4 and 8 M blocks give 32 threads 3, 6 and 12 whole rounds.
        self.assertEqual(C.value_choices("mb", Problem("s8", 64, 1536, 4096), SCHEMA, u),
                         [6, 8, 12, 16, 18, 24, 32, 36, 48, 64])

    def test_values_on_the_domain_the_plans_use(self):
        # A team of 24 on L3 domains of 6 cores: the domain, its half and double, and the team's 4 domains.
        u = self.machine(6)
        p = Problem("s8", 256, 6144, 4096, threads=24)
        self.assertEqual(C.value_choices("domain_threads", p, SCHEMA, u), [3, 6, 12, 24])
        self.assertEqual(C.value_choices("threads_cap", p, SCHEMA, u), [6, 12, 18])
        self.assertEqual(C.value_choices("col_groups", p, SCHEMA, u), [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 24])
        self.assertEqual(C.value_choices("col_groups", p, UNSTATED, u), [0, 1, 2, 3, 4, 6, 8, 12, 24])
        # A prime team: its own divisors and the uneven groups next to the domain and its half (in a build that
        # states none of the families', of BF16 alone).
        for dtype in ("bf16", "s8"):
            prime = Problem(dtype, 256, 4096, 4096, threads=31)
            self.assertEqual(C.value_choices("col_groups", prime, SCHEMA, self.machine(8)),
                             [0, 1, 3, 4, 7, 8, 9, 15, 16, 31], dtype)
        self.assertEqual(C.value_choices("col_groups", Problem("s8", 256, 4096, 4096, threads=31), UNSTATED,
                                         self.machine(8)), [0, 1, 31])
        # Space takes the machine of its plans.
        self.assertEqual(C.Space(p, SCHEMA, u, ["domain_threads"]).choices["domain_threads"], [3, 6, 12, 24])

    def test_values_on_shared_cores(self):
        # A team of 64 on 32 cores of 8-core domains plans with 16 threads a domain (team_domain_threads): the
        # values the search derives from the domain take those 16, the row groups next to them and to the team's 4
        # domains, and the domain_threads of half, one and two such domains.
        u = self.machine(8).with_overrides("physical_cores=32")
        self.assertEqual(PL.team_domain_threads(64, u), 16)
        p = Problem("s8", 256, 4096, 4096, threads=64)
        groups = C.value_choices("col_groups", p, SCHEMA, u)
        self.assertLessEqual({3, 4, 5, 15, 16, 17}, set(groups))
        self.assertEqual(C.value_choices("domain_threads", p, SCHEMA, u), [8, 16, 32, 64])
        self.assertEqual(C.value_choices("domain_threads", p, SCHEMA, self.machine(8)), [4, 8, 16, 64])
        # A dump of a team of 16 on 32 places of one core each, its two CPUs, records 16 cores; the team of 64 takes
        # all 32 (team_uarch) and the same values.
        by_core = tuple(range(1, 33))
        v = schema_mod.Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1,
                             num_cores=256, l3_domain_cores=8, physical_cores=16, cpuset_cpus=64,
                             place_cores=by_core, cpuset_cores=32, set_domain=8, machine_cores=128, machine_domain=8)
        self.assertEqual(C.value_choices("domain_threads", p, SCHEMA, v), [8, 16, 32, 64])
        self.assertEqual(C.value_choices("col_groups", p, SCHEMA, v), groups)

    def test_values_stay_bounded(self):
        u = self.machine(8)
        for t in (240, 256, 720, 1024):
            for dtype in ("bf16", "s8"):
                for k in self.KEYS:
                    vals = C.value_choices(k, Problem(dtype, 4096, 4096, 4096, threads=t), SCHEMA, u)
                    self.assertLessEqual(len(vals), C.MAX_TEAM_VALUES + 1, (t, dtype, k))
        # A team of many divisors keeps its anchors: 1, the team, the domain, the team's domains and its half.
        groups = C.value_choices("col_groups", Problem("s8", 4096, 4096, 4096, threads=720), SCHEMA, u)
        self.assertLessEqual({1, 8, 90, 360, 720}, set(groups))

    def test_every_candidate_is_legal(self):
        for t, dt in itertools.product((7, 24, 31, 33), (6, 7, 12)):
            u = self.machine(dt)
            for p in (Problem("bf16", 256, 4096, 4096, threads=t), Problem("s8", 256, 6144, 4096, threads=t)):
                sp = C.Space(p, SCHEMA, u, list(self.KEYS))
                n = 0
                for c in sp.iter_grid(1):
                    self.assertIsNone(validate_plan(c.plan, p, SCHEMA), (t, dt, c))
                    n += 1
                self.assertGreater(n, 5, (t, dt, p.dtype))


class TestUnmirroredKeys(unittest.TestCase):
    """A key of a newer build, which the plan mirror does not read, is neither searched nor measured."""

    def test_not_searched_and_dropped(self):
        self.assertEqual(C.parse_settings("newer_pct=10", NEWER), {"newer_pct": 10})
        for p in PROBLEMS:
            self.assertNotIn("newer_pct", C.search_keys(NEWER, p.dtype))
            self.assertEqual(PL.builtin_plan(p, NEWER.uarch, NEWER), PL.builtin_plan(p, NEWER.uarch, SCHEMA), p)
            # Named on purpose, its candidates resolve as dropped.
            sp = C.Space(p, NEWER, NEWER.uarch, ["newer_pct"], {"newer_pct": [10]})
            self.assertEqual(list(sp.iter_grid(1)), [])
            self.assertIsNone(sp.make({"newer_pct": 10, "nr": 16}))


if __name__ == "__main__":
    unittest.main()
