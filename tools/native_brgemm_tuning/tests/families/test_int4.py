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
"""The INT4 family (plan/families/int4.py): the INT4 tiles of one group over K, its cost model's choices
(row blocks, the K passes of one group, the batches of its groups), its row of the table and its cases
against its fixture."""

import dataclasses
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import (FamilyTable, BOTH, DOMAINS8, LARGE, LibraryPlans, MS, SCHEMA, SHAPES, SMALL, UARCH, builtin, int4, params, plan,  # noqa: E402
                     plan_of)

from native_brgemm_tuning import cost as CM  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.plan import families  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402
from native_brgemm_tuning.schema import Schema  # noqa: E402


class TestLibraryPlans(LibraryPlans, unittest.TestCase):
    FAMILY = "int4"


class TestTable(FamilyTable, unittest.TestCase):
    """The family's rows of the core's table (FAMILY: kNativeFamilyPlans) and its keys."""

    FAMILY, KEY_COUNT = "int4", 2

    def test_its_rows(self):
        family = families.int4
        row = PL.FAMILY["int4"]
        self.assertEqual((row.tall_cols, row.row_groups_any_team, row.alias_rows, row.domain_groups_by_rules),
                         (0, False, False, False))
        self.assertEqual([m for m in PL.FamilyPlan._fields[4:] if getattr(row, m) is not None],
                         ["schedule_terms", "fields", "model_plan", "validate", "tile_terms", "plan_line_tile",
                          "signature", "features"])
        self.assertIs(family.PLANS["int4"], row)
        # The row of the INT8 tile's family (native_int8_tile_family_plan) gives the members of the tile.
        tile = families.int8.int8_tile_family_plan()
        for m in ("tall_cols", "row_groups_any_team", "alias_rows", "domain_groups_by_rules", "schedule_terms",
                  "tile_terms", "signature", "features"):
            self.assertEqual(getattr(row, m), getattr(tile, m), m)


class TestOneGroupS4(unittest.TestCase):
    """s4 weights of one group over K ({1, N} weight scales) run the INT4 kernels of one group, as the
    library's rule test of s4 weights states it: the rules' plan of several groups at their rows per call."""

    def test_rules_plan_at_the_rows_of_one_group(self):
        one = SCHEMA.route_of("s4", "per_group", one_group=True)
        rows = (SCHEMA.route_max_mr(one, 1), SCHEMA.route_max_mr(one, 2))
        self.assertEqual(rows, (12, 12))
        for u in (SMALL, LARGE):
            for n, k in SHAPES:
                if k % 256:
                    continue
                for m in MS:
                    for threads in (32, 64):
                        one = Problem("s4", m, n, k, threads=threads, group=k)
                        r = plan_of("cost_model=0", Problem("s4", m, n, k, threads=threads, group=128), u)
                        want = dataclasses.replace(r, int8_rows_nv1=rows[0], int8_rows_nv2=rows[1])
                        self.assertEqual(plan_of("cost_model=0", one, u), want, one.label())
                        self.assertIsNone(PL.validate_plan(plan_of("", one, u), one, SCHEMA), one.label())

    def test_validation_of_the_rows(self):
        one, groups = Problem("s4", 32, 4096, 4096, group=4096), Problem("s4", 32, 4096, 4096, group=128)
        q = builtin(one)
        self.assertEqual((q.kind, q.int8_rows_nv1, q.int8_rows_nv2), ("int4", 12, 12))
        self.assertIsNone(PL.validate_plan(q, one, SCHEMA))
        self.assertIn("no INT4 kernel", PL.validate_plan(q, groups, SCHEMA))
        # A build without the kernels of one group runs the group kernels for every s4 weight.
        group_kernels = [k for k in SCHEMA.doc["kernels"]
                         if not (k["kind"] == "int4" and k["int8_schemes"] == ["per_channel"])]
        older = Schema(dict(SCHEMA.doc, kernels=group_kernels))
        r = PL.builtin_plan(one, UARCH, older)
        self.assertEqual((r.int8_rows_nv1, r.int8_rows_nv2), (12, 6))
        self.assertIsNone(PL.validate_plan(r, one, older))
        self.assertIn("no INT4 kernel", PL.validate_plan(q, one, older))


class TestInt4Choices(unittest.TestCase):
    def test_rules_keep_their_groups_of_any_team(self):
        # As NativeCostModel.RulesKeepTheirGroupsOfAnyTeam states it.
        def at(t, text=""):
            return plan(DOMAINS8, int4(1536, 8192, 28672, t, 28672), text)

        for t in range(120, 125):
            self.assertEqual(at(t).col_groups, 0 if t == 121 else 8, t)
            self.assertEqual(at(t).col_groups, at(t, "cost_model=0").col_groups, t)

    def test_row_blocks(self):
        for u in BOTH:
            for n, k, mb in ((6656, 19968, 64), (3840, 15360, 32)):
                p = int4(128, n, k, 32, 128)
                r = plan(u, p, "cost_model=0")
                self.assertEqual(r.m_blocks, 1)
                q = plan(u, p)
                self.assertEqual((q.mb, q.nr, q.threads, q.col_groups), (mb, r.nr, r.threads, 0), (n, u.l3_bytes))
                self.assertLess(CM.plan_cost(q, p, u, params(), SCHEMA).cycles,
                                0.95 * CM.plan_cost(r, p, u, params(), SCHEMA).cycles)
                for pin in ("mb=128", "col_groups=0", "schedule=slice", "cm_int4_min_m=0", "cm_int4_min_m=129",
                            "cm_gain_pct=100"):
                    self.assertEqual(plan(u, p, pin), plan(u, p, pin + ",cost_model=0"), pin)
            below = int4(47, 6656, 19968, 32, 128)
            self.assertEqual(plan(u, below), plan(u, below, "cost_model=0"))
            self.assertGreater(plan(u, below, "cm_int4_min_m=47").m_blocks, 1)

    def test_one_group_row_blocks_at_the_group_kernel_rows(self):
        # The row blocks of a weight of one group over K are those the model rates at the group
        # kernel's rows per call (the plan at int8_mr=6); the plan keeps the 12 rows per call of the
        # kernels of one group.
        blocked = 0
        for u in BOTH:
            for n, k in ((7680, 5120), (6656, 4096), (4608, 6656), (3840, 15360), (6656, 19968), (128256, 4096)):
                for m in (48, 55, 64, 80, 96, 112, 128):
                    p = int4(m, n, k, 32, k)
                    q, g = plan(u, p), plan(u, p, "int8_mr=6")
                    self.assertEqual((q.int8_rows_nv2, g.int8_rows_nv2), (12, 6), (m, n, k))
                    self.assertEqual((q.mb, q.m_blocks), (g.mb, g.m_blocks), (m, n, k, u.l3_domain_cores))
                    self.assertIsNone(PL.validate_plan(q, p, SCHEMA), (m, n, k))
                    blocked += q.m_blocks > 1
        self.assertGreater(blocked, 0)

    def test_one_group_takes_the_l2_share(self):
        def passes(q, k):
            quads = k // 4
            return quads // families.int4.int4_pass_quads(q, quads, 32, min(q.mb, 32), q.int8_rows_nv2)

        for u in BOTH:
            l2 = u.l2_bytes * params()["int8_l2_pct"] // 100
            dn = int4(32, 4096, 14336, 32, 14336)
            r = plan(u, dn, "cost_model=0")
            self.assertLess(r.int8_pass_budget, l2)
            self.assertGreater(passes(r, 14336), 1)
            for text in ("", "cm_pass_calls=1", "cm_pass_calls=3"):
                q = plan(u, dn, text)
                self.assertEqual((q.int8_pass_budget, passes(q, 14336)), (l2, 1), text)
            lm = plan(u, int4(128, 128256, 4096, 32, 4096))
            self.assertEqual((lm.int8_pass_budget, passes(lm, 4096)), (l2, 1))
            self.assertEqual(plan(u, int4(16, 4096, 14336, 32, 14336)).int8_pass_budget, l2)
            wide = plan(u, int4(32, 5120, 32768, 32, 32768))
            self.assertEqual(wide.int8_pass_budget, l2)
            self.assertGreater(passes(wide, 32768), 1)
            self.assertLess(plan(u, int4(128, 128256, 4096, 32, 128)).int8_pass_budget, l2)

    def test_s4_plans_and_lines(self):
        p = int4(16, 4096, 4096, 32, 128)
        q = PL.builtin_plan(p, DOMAINS8, SCHEMA)
        self.assertEqual((q.kind, q.int8_rows_nv1, q.int8_rows_nv2), ("int4", 12, 6))
        # One group over K: the kernels of one group, 12 rows per call at both widths.
        one = int4(16, 4096, 4096, 32, 4096)
        self.assertEqual(PL.plan_log_fields(PL.builtin_plan(one, DOMAINS8, SCHEMA), one)["int8_rows"], "12/12")
        # A decode plan's groups take batches of the int4_l1_pct share of L1: by default half of L1 where the
        # weight fits the L2 of the plan's threads (8 MiB, 32 threads) and the source rows of its row block fit
        # one L2, else 125 percent of it (8 MiB over 4 threads, 56 MiB over 32); a set share holds whatever the
        # weight.
        self.assertEqual(q.int8_pass_budget, min(DOMAINS8.l2_bytes // 2, DOMAINS8.l1d_bytes * 50 // 100))
        for other in (int4(16, 4096, 4096, 4, 128), int4(16, 28672, 4096, 32, 128)):
            self.assertEqual(plan(DOMAINS8, other).int8_pass_budget, DOMAINS8.l1d_bytes * 125 // 100, other)
            self.assertEqual(plan(DOMAINS8, other, "int4_l1_pct=50").int8_pass_budget,
                             DOMAINS8.l1d_bytes * 50 // 100, other)
        self.assertEqual(plan(DOMAINS8, p, "int4_l1_pct=125").int8_pass_budget, DOMAINS8.l1d_bytes * 125 // 100)
        self.assertEqual(plan(DOMAINS8, p, "int4_l1_pct=0").int8_pass_budget, DOMAINS8.l2_bytes // 2)
        # The bounds, as NativeTuningRules.Int4GroupBatchesBoundedBySourceRowsAndCores: 4096 x 14336 (28 MiB
        # over 32 threads) takes half of L1 while M x 14336 bytes of source rows fit one L2 (M at most 73); the
        # L2 caches are the threads' cores (64 threads of 32 cores hold 32 MiB, under 28672 x 4096's 56 MiB),
        # one a thread when the cores are unknown.
        half, wide = DOMAINS8.l1d_bytes * 50 // 100, DOMAINS8.l1d_bytes * 125 // 100
        for u in BOTH:
            for m, budget in ((7, half), (32, half), (64, half), (73, half), (74, wide), (96, wide), (128, wide)):
                q = plan(u, int4(m, 4096, 14336, 32, 128))
                self.assertEqual((q.mb, q.int8_pass_budget), (m, budget), m)
                self.assertEqual(plan(u.with_overrides("physical_cores=32"), int4(m, 4096, 14336, 32, 128))
                                 .int8_pass_budget, budget, m)
            cores = {c: u.with_overrides("physical_cores=%d" % c) for c in (16, 32, 64)}
            for m in (7, 128):
                self.assertEqual(plan(u, int4(m, 4096, 4096, 32, 128)).int8_pass_budget, half, m)
                self.assertEqual(plan(u, int4(m, 28672, 4096, 64, 128)).int8_pass_budget, half, m)
                self.assertEqual(plan(cores[64], int4(m, 28672, 4096, 64, 128)).int8_pass_budget, half, m)
                self.assertEqual(plan(cores[32], int4(m, 28672, 4096, 64, 128)).int8_pass_budget, wide, m)
                self.assertEqual(plan(cores[16], int4(m, 4096, 4096, 32, 128)).int8_pass_budget, half, m)
                self.assertEqual(plan(cores[16], int4(m, 4096, 14336, 32, 128)).int8_pass_budget, wide, m)
        fields = PL.plan_log_fields(q, p)
        self.assertEqual((fields["int8_scheme"], fields["gs"], fields["pass_budget"]),
                         ("per_group", "128", str(q.int8_pass_budget)))
        self.assertNotIn("int8_pass", fields)
        self.assertNotIn("kc", fields)
        # Per-channel keys do not reach an s4 call.
        r = PL.resolve(p, {"int8_kc": 512}, DOMAINS8, SCHEMA)
        self.assertFalse(r.applied)
        self.assertEqual(PL.resolve(p, {"int8_kc": 512, "int8_mr": 4}, DOMAINS8, SCHEMA).plan.int8_rows_nv1, 4)


if __name__ == "__main__":
    unittest.main()
