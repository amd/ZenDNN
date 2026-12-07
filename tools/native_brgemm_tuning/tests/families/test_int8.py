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
"""The INT8 family (plan/families/int8.py): the INT8 tile's rows, K passes, tiles of slabs, row groups,
kernel sets and signatures, the per-group tiles, its row of the table and its cases against its fixture."""

import dataclasses
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import (FamilyTable, DOMAINS8, LibraryPlans, SCHEMA, SMALL, UARCH, builtin, params, plan_of, rules_off)  # noqa: E402

from native_brgemm_tuning import candidates as C  # noqa: E402
from native_brgemm_tuning import cost as CM  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.plan import families  # noqa: E402
from native_brgemm_tuning.plan.families import int8  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402


class TestLibraryPlans(LibraryPlans, unittest.TestCase):
    FAMILY = "int8"


class TestTable(FamilyTable, unittest.TestCase):
    """The family's rows of the core's table (FAMILY: kNativeFamilyPlans) and its keys."""

    FAMILY, KEY_COUNT = "int8", 9

    def test_its_rows(self):
        family = families.int8
        row = PL.FAMILY["int8"]
        self.assertEqual((row.tall_cols, row.row_groups_any_team, row.alias_rows, row.domain_groups_by_rules),
                         (0, False, False, False))
        self.assertEqual([m for m in PL.FamilyPlan._fields[4:] if getattr(row, m) is not None],
                         ["schedule_terms", "fields", "model_plan", "validate", "tile_terms", "plan_line_tile",
                          "signature", "features"])
        self.assertIs(family.PLANS["int8"], row)
        # The row of the INT8 tile's family (native_int8_tile_family_plan) gives the members of the tile.
        tile = families.int8.int8_tile_family_plan()
        for m in ("tall_cols", "row_groups_any_team", "alias_rows", "domain_groups_by_rules", "schedule_terms",
                  "tile_terms", "signature", "features"):
            self.assertEqual(getattr(row, m), getattr(tile, m), m)


class TestInt8Rules(unittest.TestCase):
    """The INT8 tile: its rows per call and K passes, its tiles of slabs, its row groups outside
    BF16, the accumulator sets of its kernels and the signatures of its calls, as the library's
    tests state them."""

    def plan(self, text, m, n, k, dtype="bf16", uarch=SMALL, threads=32):
        return plan_of(text, Problem(dtype, m, n, k, threads=threads), uarch, SCHEMA)

    def test_int8_rows_are_clamped_to_the_kernels(self):
        q = builtin(Problem("s8", 8, 6144, 4096))
        self.assertEqual((q.int8_rows_nv1, q.int8_rows_nv2), (12, 12))
        self.assertEqual(q.int8_pass_budget, UARCH.l2_bytes // 2)

    def test_int8_pass_quads(self):
        q = dataclasses.replace(rules_off(Problem("s8", 64, 4096, 4096)), int8_pass_budget=4096)
        self.assertEqual(int8.int8_pass_quads(q, 1024, 32, 6, 12), 1024)  # one row call: all of K
        self.assertEqual(int8.int8_pass_quads(q, 1024, 32, 24, 12), 23)  # 4096 // (4 * 44) = 23 per pass: 45 passes
        self.assertEqual(int8.int8_pass_quads(dataclasses.replace(q, int8_pass_quads=100), 1024, 32, 24, 12), 100)

    def test_traffic_rule_takes_the_domain_groups_of_any_team(self):
        # As NativeCostModel.TrafficRuleTakesTheDomainGroupsOfAnyTeam states it for INT8: row groups of
        # the domain's 8 threads at 32 threads and at 31 (the last group of 7).  FP32, which the cost model
        # does not price, stays a slice at 32 and takes the domain's groups of the traffic rule at 31.
        self.assertEqual([self.plan("", 8192, 4096, 4096, "s8", threads=t).col_groups for t in (32, 31)], [8, 8])
        self.assertEqual([self.plan("", 8192, 4096, 4096, "f32", threads=t).col_groups for t in (32, 31)], [0, 8])

    def test_odd_teams_weigh_two_row_groups_of_their_halves(self):
        # As NativeCostModel.Int8OddTeamsWeighTwoRowGroupsOfTheirHalves states it.
        for t in (3, 5, 7):
            q = self.plan("", 64, 256, 4096, "s8", threads=t)
            self.assertEqual((q.m_blocks, q.col_groups), (1, (t + 1) // 2), t)

    def test_wide_int8_tiles_pass_and_pair_at_their_width(self):
        # The calls of an INT8 tile of several slabs take each row call in turn, so its L1 pass covers
        # the tile's columns (native_int8_pass_cols); a gated call pairs its halves at the pinned width.
        p = Problem("s8", 64, 4096, 4096)
        narrow, wide = plan_of("nr=32,mb=64", p, SMALL, SCHEMA), plan_of("nr=128,mb=64", p, SMALL, SCHEMA)
        self.assertEqual((int8.int8_pass_cols(narrow), int8.int8_pass_cols(wide)), (32, 128))
        self.assertGreater(narrow.int8_pass_quads, wide.int8_pass_quads)
        self.assertGreater(wide.int8_pass_quads, 0)
        self.assertNotEqual(PL.effective_signature(wide, p), PL.effective_signature(
            plan_of("nr=128,mb=64,int8_l2_pct=1,l1_pass=0", p, SMALL, SCHEMA), p))
        self.assertEqual(int8.int8_pass_cols(plan_of("nr=32,int8_cw=16", p, SMALL, SCHEMA)), 16)
        g = Problem("s8", 16, 4096, 4096, epilogue="gated")
        q = plan_of("nr=128", g, SMALL, SCHEMA)
        self.assertEqual(PL.paired_plan(q, g, 128), q)
        self.assertEqual(PL.compare_with_log(q, g, dict(PL.plan_log_fields(q, g), pairing="128")), [])
        # Its paired tiles take that pass too; tiles the pairing widened take the plan's pass of one call.
        d = plan_of("nr=32", g, SMALL, SCHEMA)
        self.assertEqual((int8.int8_pass_cols(PL.paired_plan(q, g, 128)),
                          int8.int8_pass_cols(PL.paired_plan(d, g, 64))), (128, 32))

    def test_step_floor_counts_the_kernels_sets(self):
        only = "cm_call_cycles=0,cm_tall_pct=0,cm_l2_bytes=4096,cm_l3_cycles=0"
        model = only + ",cm_fma_lat=0"
        slow = DOMAINS8.with_overrides("int8_lat=64")
        for m in (2, 12):
            p = Problem("s8", m, 4096, 4096)
            q = PL.heuristic_plan(p, slow, params(model), SCHEMA)
            nv = int8.int8_col_width(q, q.nr) // 16
            rows = min(m, q.mb, int8.int8_call_rows(q, nv))
            sets = int8.int8_kernel_sets(rows, nv)
            self.assertEqual(sets > 1, m == 2)
            self.assertEqual(CM.plan_cost(q, p, slow, params(only + ",cm_fma_lat=64"), SCHEMA).core,
                             sets * CM.plan_cost(q, p, slow, params(model), SCHEMA).core)
        shapes = ((1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (5, 1), (3, 2), (12, 1))
        self.assertEqual([int8.int8_kernel_sets(r, nv) for r, nv in shapes], [4, 4, 4, 2, 2, 1, 1, 1])

    def test_every_tile_signs_the_k_passes_of_its_calls(self):
        def sig(text, p):
            return PL.effective_signature(plan_of(text, p), p)

        # N 1000 pads to 1024: its tiles of 128 columns take 4 passes of 256 quads under the budgets of
        # 14 and 15% of the L2, but the tail tile's 104 columns take their calls one at a time, and its
        # calls of 32 columns take 2 passes, then 1.
        base = "nr=128,mb=32,int8_mr=6,l1_pass=0"
        p = Problem("s8", 64, 1000, 4096)
        self.assertEqual(int8.int8_turn_runs(plan_of(base, p), p, False), [(16, 1, 16), (32, 1, 32), (32, 4, 128)])
        self.assertNotEqual(sig(base + ",int8_l2_pct=14", p), sig(base + ",int8_l2_pct=15", p))
        # On pack blocks of 64 columns, the calls of every other tile of 32 start in the middle of a
        # block and size their pass at 64 columns: 2 passes under a budget of 256 KiB, 1 under 512.
        base = "nr=32,mb=32,int8_mr=6,l1_pass=0"
        p = Problem("s8", 64, 4096, 4096, pack_nr=64)
        self.assertEqual(int8.int8_turn_runs(plan_of(base, p), p, False), [(32, 1, 32), (32, 1, 64)])
        self.assertNotEqual(sig(base, p), sig(base + ",int8_l2_pct=25", p))
        self.assertEqual(sig(base, dataclasses.replace(p, pack_nr=32)),
                         sig(base + ",int8_l2_pct=25", dataclasses.replace(p, pack_nr=32)))

    def test_a_call_reading_the_up_run_signs_its_k_pass_at_twice_its_width(self):
        # N 4128 pairs the s8 tiles of 32 columns at 32: a call reads its second 16 columns from the up
        # run and sizes its K pass at 64 columns, so a 256 KiB budget (int8_l2_pct=25) takes two passes
        # where the built-in 512 KiB takes one.  A store call, and tiles paired at 64 (N 4096), take one
        # pass under either budget.
        base = {"mb": 32, "int8_mr": 6, "l1_pass": 0}
        for n, epilogue, differ in ((4128, "gated", True), (4128, "store", False), (4096, "gated", False)):
            p = Problem("s8", 64, n, 4096, epilogue=epilogue)
            sp = C.Space(p, SCHEMA, DOMAINS8)
            cands = [sp.make(base), sp.make(dict(base, int8_l2_pct=25))]
            self.assertEqual([c.plan.int8_pass_budget for c in cands], [512 << 10, 256 << 10])
            self.assertEqual(cands[0].sig != cands[1].sig, differ, (n, epilogue))
            self.assertEqual(len(C.unique(cands, sp)), 2 if differ else 1, (n, epilogue))

    def test_paired_int8_tiles_sign_the_pass_and_the_order_of_their_calls(self):
        # Tiles the pairing widened (a plan of 32 columns pairs at 64 here) take one call at a time, with
        # a K pass of its 32 columns: one pass under the 512 and the 256 KiB budget.  The paired tiles of
        # a plan 128 columns wide take their four calls in turn over a pass of 128 columns: 512 against
        # 342 quads.
        base = {"mb": 32, "int8_mr": 6, "l1_pass": 0}
        p = Problem("s8", 64, 4096, 4096, epilogue="gated")
        sp = C.Space(p, SCHEMA, DOMAINS8)
        for nr, width, differ in ((32, 64, False), (128, 128, True)):
            cands = [sp.make(dict(base, nr=nr)), sp.make(dict(base, nr=nr, int8_l2_pct=25))]
            self.assertEqual(PL.paired_width(cands[0].plan, p), width)
            self.assertEqual(cands[0].sig != cands[1].sig, differ, nr)
            self.assertEqual(len(C.unique(cands, sp)), 2 if differ else 1, nr)
        # A plan of 64 columns runs the widened plan's tiles, but its two calls take each row call in
        # turn: another order once a tile takes more than one row call (6 rows per call), the same one
        # at M 8.
        widened, wide = sp.make(dict(base, nr=32)), sp.make(dict(base, nr=64))
        self.assertTrue(PL.paired_plan(widened.plan, p, 64).paired_wider)
        self.assertNotEqual(widened.sig, wide.sig)
        self.assertEqual(len(C.unique([widened, wide], sp)), 2)
        d = C.Space(Problem("s8", 8, 4096, 4096, epilogue="gated"), SCHEMA, DOMAINS8)
        self.assertEqual(d.make({}).sig, d.make({"nr": 64}).sig)


class TestPerGroup(unittest.TestCase):
    """Per-group INT8 calls: the group kernel's rows, no INT8 L1 pass, and the keys of the scheme."""

    def test_group_tiles(self):
        g, c = Problem("s8", 32, 4096, 4096, int8_scheme="per_group"), Problem("s8", 32, 4096, 4096)
        qg, qc = builtin(g), builtin(c)
        self.assertEqual((qg.int8_rows_nv1, qg.int8_rows_nv2),
                         (SCHEMA.route_max_mr(SCHEMA.route(g), 1), SCHEMA.route_max_mr(SCHEMA.route(g), 2)))
        self.assertEqual((qc.int8_rows_nv1, qc.int8_rows_nv2), (12, 12))
        self.assertLess(qg.int8_rows_nv2, 12)
        self.assertGreater(qc.int8_pass_quads, 0)
        self.assertEqual(qg.int8_pass_quads, 0)
        self.assertEqual(qg.int8_scheme, "per_group")
        self.assertIsNone(PL.validate_plan(qg, g, SCHEMA))
        # The group kernel serves fewer rows per call at 32 columns than the per-channel one.
        rows = qg.int8_rows_nv2 + 1
        wide = dataclasses.replace(qg, int8_rows_nv2=rows)
        self.assertIsNone(PL.validate_plan(dataclasses.replace(qc, int8_rows_nv2=rows), c, SCHEMA))
        self.assertIn("scheme", PL.validate_plan(wide, g, SCHEMA))

    def test_keys_of_the_scheme(self):
        g = Problem("s8", 32, 4096, 4096, int8_scheme="per_group")
        cfg = {"int8_kc": 64, "l1_pass": 0, "int8_mr": 4, "kc": 512}
        self.assertEqual(PL.scheme_config(cfg, g, SCHEMA), {"int8_mr": 4, "kc": 512})
        self.assertEqual(PL.scheme_config(cfg, Problem("s8", 32, 4096, 4096), SCHEMA), cfg)
        r = PL.resolve(g, {"int8_kc": 64, "l1_pass": 0}, UARCH, SCHEMA)
        self.assertFalse(r.applied)
        self.assertIn("per_group", r.reason)
        r = PL.resolve(g, cfg, UARCH, SCHEMA)
        self.assertTrue(r.applied)
        self.assertEqual((r.plan.int8_rows_nv1, r.plan.int8_pass_quads), (4, 0))

    def test_problem_identity(self):
        g, c = Problem("s8", 8, 4096, 4096, int8_scheme="per_group"), Problem("s8", 8, 4096, 4096)
        self.assertEqual(Problem.parse(g.key()), g)
        self.assertIn(",int8_scheme=per_group", g.key())
        self.assertNotIn("int8_scheme", c.key())
        self.assertNotIn("int8_scheme", c.to_dict())
        self.assertEqual(Problem.from_dict(g.to_dict()), g)
        with self.assertRaises(ValueError):
            Problem("bf16", 1, 32, 32, int8_scheme="per_group")
        with self.assertRaises(ValueError):
            Problem("s8", 1, 32, 32, int8_scheme="per_row")


if __name__ == "__main__":
    unittest.main()
