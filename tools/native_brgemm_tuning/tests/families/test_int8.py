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
from helpers import (FamilyTable, DOMAINS8, LARGE, LibraryPlans, SCHEMA, SMALL, UARCH, builtin, params, plan_of,  # noqa: E402
                     rules_off)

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

    FAMILY, KEY_COUNT = "int8", 13

    def test_its_rows(self):
        family = families.int8
        row = PL.FAMILY["int8"]
        self.assertEqual((row.tall_cols, row.row_groups_any_team, row.alias_rows, row.domain_groups_by_rules),
                         (0, False, False, False))
        self.assertEqual([m for m in PL.FamilyPlan._fields[4:] if getattr(row, m) is not None],
                         ["tile_cols", "schedule_terms", "fields", "model_plan", "validate", "tile_terms",
                          "plan_line_tile", "signature", "features"])
        self.assertIs(family.PLANS["int8"], row)
        # The row of the INT8 tile's family (native_int8_tile_family_plan) gives the members of the tile: the
        # widest tile of the wide calls is the INT8 row's alone.
        tile = families.int8.int8_tile_family_plan()
        self.assertIsNone(tile.tile_cols)
        self.assertIsNone(PL.FAMILY["int4"].tile_cols)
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

    def test_int8_wide_calls_and_u8_view(self):
        # As NativeTuningPlan.Int8WideCallsAndU8View states them: the per-channel INT8 plans of a
        # machine of int8_wide_dot (the CPU's identity or the model's item, whatever rates a model gives its
        # kernels) take wide calls of 6 rows on tiles of 64 columns from 32 rows (a call of at most
        # l1_pass_max_mb rows only where the threads take the wide tiles evenly), and the u8 view of an s8
        # source from 64 rows where the call's products per thread pay for the rewrite.  Another machine takes
        # neither by the rules, and a call of fewer than 32 rows plans as on it.
        wide = LARGE.with_overrides("int8_wide_dot=1")
        self.assertEqual((PL.machine(wide).has(int8.WIDE_DOT), PL.machine(LARGE).has(int8.WIDE_DOT)), (True, False))
        self.assertFalse(PL.machine(LARGE.with_overrides("int8_ipc=4")).has(int8.WIDE_DOT))
        self.assertTrue(PL.machine(wide.with_overrides("int8_ipc=2,bf16_ipc=2,fp32_ipc=2")).has(int8.WIDE_DOT))
        # The item leaves the source of the model's rates as it is, and the flags of the machine model hold it.
        self.assertEqual((wide.dot_source, wide.priced), (LARGE.dot_source, LARGE.priced))
        self.assertEqual((wide.flags, LARGE.flags), (frozenset({int8.WIDE_DOT}), frozenset()))
        self.assertFalse(wide.with_overrides("int8_wide_dot=0").has(int8.WIDE_DOT))
        gate = int8.U8_SRC_MIN_WORK * 32
        for n, k in ((4096, 4096), (6144, 4096), (24576, 4096), (4096, 12288)):
            for m in (8, 12, 23, 24, 31, 32, 48, 63, 64, 128, 1024):
                p = Problem("s8", m, n, k)
                q, b = plan_of("", p, wide), plan_of("", p, LARGE)
                self.assertIsNone(PL.validate_plan(q, p, SCHEMA), p)
                self.assertEqual((q.int8_wide_rows, q.nr), (6, 64) if m >= 32 else (0, 32), p)
                self.assertEqual(q.int8_src_u8, m >= 64 and m * n * k >= gate, p)
                self.assertEqual((b.int8_wide_rows, b.int8_src_u8, b.nr), (0, False, 32), p)
                if m < 32:
                    self.assertEqual(q, b, p)
        for m in (8, 12, 23, 24, 31, 32, 48, 63, 64, 128, 1024):
            p = Problem("s8", m, 4096, 4096)
            q = plan_of("", p, wide)
            # The helpers of the tiles follow the plan.
            self.assertEqual((int8.int8_wide_col_width(q, 128), int8.int8_wide_col_width(q, 48)),
                             (64 if m >= 32 else 32, 32), m)
            self.assertEqual((int8.int8_col_width(q, 128), int8.int8_wide_call_rows(q, int8.WIDE_NV)),
                             (32, q.int8_wide_rows), m)
        # The view only where the call's products, M * N * K, are at least 30 Mi per thread; the key gives it
        # to any call.
        self.assertEqual(int8.U8_SRC_MIN_WORK, 30 << 20)
        for m, n, k, threads, view in ((512, 256, 256, 32, False), (512, 4096, 1024, 32, True),
                                       (64, 4096, 3840, 32, True), (64, 4096, 3776, 32, False),
                                       (128, 1024, 1408, 32, False), (24, 10240, 4096, 32, False),
                                       (63, 65536, 5120, 32, False), (64, 5120, 4096, 32, True),
                                       (64, 4096, 2048, 16, True),
                                       (64, 4096, 2048, 32, False), (64, 4096, 4096, 64, False),
                                       (128, 4096, 4096, 64, True), (192, 4096, 4096, 64, True)):
            p = Problem("s8", m, n, k, threads=threads)
            self.assertEqual(plan_of("", p, wide).int8_src_u8, view, p)
            self.assertTrue(plan_of("int8_u8_src=1", p, wide).int8_src_u8, p)
            self.assertFalse(plan_of("", p, LARGE).int8_src_u8, p)
        # A call of at most l1_pass_max_mb rows takes the wide tiles only where they lengthen the busiest
        # worker's share by at most an eighth; a call of more rows, and a row count the key sets, take them
        # at any count.
        for n, threads, even in ((2816, 32, False), (5120, 32, False), (4608, 32, False), (6656, 32, False),
                                 (2560, 32, False), (3456, 32, True), (3840, 32, True), (4096, 32, True),
                                 (35840, 32, True), (39936, 32, True), (2816, 16, True), (2816, 8, True),
                                 (5120, 64, False)):
            self.assertEqual(int8.wide_tiles_even(n, threads), even, (n, threads))
            for m in (32, 48, 64, 65, 96, 128, 1024):
                p = Problem("s8", m, n, 4096, threads=threads)
                q = plan_of("", p, wide)
                self.assertEqual(q.int8_wide_rows, 6 if even or m > 64 else 0, p)
                self.assertEqual(plan_of("int8_wide_min_m=32", p, wide).int8_wide_rows, 6, p)
                self.assertEqual(plan_of("l1_pass_max_mb=16", p, wide).int8_wide_rows, 6, p)
                if not (even or m > 64):
                    self.assertEqual(q, dataclasses.replace(plan_of("", p, LARGE),
                                                            int8_src_u8=q.int8_src_u8), p)
        # The keys give either to any machine, and none where set to 0.
        p = Problem("s8", 1024, 4096, 4096)
        self.assertEqual(plan_of("int8_wide_min_m=1", p, LARGE).int8_wide_rows, 6)
        self.assertEqual(plan_of("int8_wide_min_m=0", p, wide).int8_wide_rows, 0)
        self.assertTrue(plan_of("int8_u8_src=1", p, LARGE).int8_src_u8)
        self.assertFalse(plan_of("int8_u8_src=0", p, wide).int8_src_u8)
        # The view of a plan of calls of 32 columns from the same 64 rows.
        for m in (24, 32, 48, 63, 64, 65, 96, 128, 129, 192):
            v = Problem("s8", m, 4096, 12288)
            self.assertEqual((plan_of("", v, wide).int8_src_u8, plan_of("int8_wide_min_m=0", v, wide).int8_src_u8,
                              plan_of("int8_u8_src=1", v, wide).int8_src_u8),
                             (m >= 64, m >= 64, True), m)
        # Calls the wide calls do not serve keep tiles of 32 columns: an N that is not whole tiles of 64,
        # blocks of 64 columns, a gated call, calls of 16 columns only; a pinned nr below 64 has none, and
        # int8_mr bounds their rows.
        for other in (Problem("s8", 1024, 4096 + 32, 4096), Problem("s8", 1024, 4096, 4096, pack_nr=64),
                      Problem("s8", 1024, 4096, 4096, epilogue="gated")):
            self.assertEqual((plan_of("", other, wide).int8_wide_rows, plan_of("", other, wide).nr), (0, 32), other)
        self.assertEqual(plan_of("int8_cw=16", p, wide).int8_wide_rows, 0)
        self.assertEqual(plan_of("nr=32", p, wide).int8_wide_rows, 0)
        self.assertEqual((plan_of("nr=128", p, wide).int8_wide_rows, plan_of("int8_mr=4", p, wide).int8_wide_rows),
                         (6, 4))
        # A build without the kernels of 64 columns, or a schema of a build before the keys, has none of
        # them.
        older = type(SCHEMA)({k: v for k, v in SCHEMA.doc.items() if k != "int8_wide"}, "no wide kernels")
        self.assertEqual((older.int8_wide_cols, older.int8_wide_max_mr), (0, 0))
        self.assertEqual(plan_of("", p, wide, older).int8_wide_rows, 0)
        before = type(SCHEMA)(dict(SCHEMA.doc, keys=[k for k in SCHEMA.doc["keys"]
                                                    if k["name"] not in int8.RULE_OFF]), "before the keys")
        q = PL.builtin_plan(p, wide, before)
        self.assertEqual((q.int8_wide_rows, q.int8_src_u8, q.nr), (0, False, 32))
        # A single row block of more than l1_pass_max_mb rows on a wide L3
        # domain keeps all of K by the rule.
        for m in (65, 96, 128):
            p = Problem("s8", m, 4096, 4096)
            self.assertEqual(plan_of("", p, wide).int8_pass_quads, 0, m)
            self.assertTrue(plan_of("", p, wide).int8_src_u8, m)
            self.assertEqual(plan_of("", p, LARGE).int8_pass_quads, 0, m)
        self.assertEqual(plan_of("", Problem("s8", 129, 4096, 4096), wide).int8_pass_quads, 0)
        # Neither a per-group plan nor another type takes any of them, by the rules or by the keys.
        every = "int8_wide_min_m=1,int8_u8_src=1"
        for p in (Problem("s8", 1024, 4096, 4096, int8_scheme="per_group"), Problem("bf16", 1024, 4096, 4096),
                  Problem("s4", 1024, 4096, 4096, group=128, scale_bytes=2)):
            for text in ("", every):
                q = plan_of(text, p, wide)
                self.assertEqual((q.int8_wide_rows, q.int8_src_u8), (0, False), (p, text))
                self.assertIsNone(PL.validate_plan(q, p, SCHEMA), (p, text))
            bad = dataclasses.replace(plan_of("", p, wide), int8_src_u8=True)
            if p.int8:
                self.assertIn("outside a per-channel plan", PL.validate_plan(bad, p, SCHEMA))
        p = Problem("s8", 128, 4096, 4096)
        self.assertIn("no INT8 kernel of 64 columns",
                      PL.validate_plan(dataclasses.replace(plan_of("", p, wide), int8_wide_rows=7), p, SCHEMA))
        # A gated call, whose tiles pair its halves, takes no wide calls.
        g = Problem("s8", 64, 4096, 4096, epilogue="gated")
        pinned = plan_of("nr=64,int8_wide_min_m=1", g, wide)
        self.assertEqual((pinned.int8_wide_rows, PL.paired_plan(pinned, g, 64).int8_wide_rows), (0, 0))
        # The view is part of a plan's work where a tile takes it. The plan
        # line names it.
        base = plan_of("", p, wide)
        sig = PL.effective_signature(base, p)
        for text in ("int8_u8_src=0", "int8_wide_min_m=0"):
            self.assertNotEqual(PL.effective_signature(plan_of(text, p, wide), p), sig, text)
        # A u8 source is read as it is: the view is no part of its call's work.
        u8 = Problem("s8", 128, 4096, 4096, src="u8")
        self.assertEqual(PL.effective_signature(plan_of("int8_u8_src=0", u8, wide), u8),
                         PL.effective_signature(plan_of("", u8, wide), u8))
        fields = PL.plan_log_fields(base, p)
        self.assertEqual([fields[f] for f in ("int8_wide", "int8_src")], ["6", "u8"])
        self.assertEqual(PL.compare_with_log(base, p, fields), [])
        off = PL.plan_log_fields(plan_of("int8_wide_min_m=0,int8_u8_src=0", p, wide), p)
        for name in ("int8_wide", "int8_src"):
            self.assertNotIn(name, off)
        # A line without them is one of a plan without them.
        self.assertEqual(PL.compare_with_log(
            plan_of("int8_wide_min_m=0,int8_u8_src=0", p, wide), p, off), [])
        # The u8 view takes the call's source quantization out of its tile region (dq_taken).
        self.assertEqual(PL.compare_with_log(base, p, off),
                         ["nr: model 64, log 32", "tiles: model 64, log 128", "int8_dq: model separate, log shared",
                          "int8_wide: model 6, log 0", "int8_src: model u8, log s8"])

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


class TestSourceQuantization(unittest.TestCase):
    """Where a call quantizes a bf16 / f32 source per token (Plan.int8_dq, int8_dq_fuse and int8_dq_fuse_max_m),
    as the library's NativeBrgemmInt8FusedDqRule states it."""

    def test_the_mode_a_call_takes(self):
        # As the library's call takes it (native_int8_fuses_dq) and its line names it (int8_dq): the plan's mode,
        # else separate where the region cannot take the source whatever the plan: the u8 view of a per-channel
        # plan, a K of part of a weight word.  The logged fields compare it, and the signature follows it.
        p = Problem("s8", 8, 4096, 4096)
        q = builtin(p)
        self.assertEqual((q.int8_dq, int8.dq_taken(q, p), PL.plan_log_fields(q, p)["int8_dq"]),
                         ("shared", "shared", "shared"))
        self.assertIn("int8_dq", PL.LOG_PLAN_FIELDS)
        u8 = dataclasses.replace(q, int8_src_u8=True)
        self.assertEqual(int8.dq_taken(u8, p), "separate")
        self.assertEqual(len({PL.effective_signature(dataclasses.replace(u8, int8_dq=m), p)
                              for m in ("separate", "worker", "shared")}), 1)
        self.assertEqual(len({PL.effective_signature(dataclasses.replace(q, int8_dq=m), p)
                              for m in ("separate", "worker", "shared")}), 3)
        odd = Problem("s8", 8, 4096, 4094)
        self.assertEqual(int8.dq_taken(dataclasses.replace(builtin(odd), int8_dq="shared"), odd), "separate")
        # A source the call does not quantize: no int8_dq on its line.
        pre = Problem("s8", 8, 4096, 4096, src="s8")
        self.assertNotIn("int8_dq", PL.plan_log_fields(builtin(pre), pre))
        # A source the library does not quantize (an integer one, whatever its dynamic flag): separate, no int8_dq.
        ints = Problem("s8", 8, 4096, 4096, src="s8", dynamic=True)
        self.assertEqual(builtin(ints).int8_dq, "separate")
        self.assertNotIn("int8_dq", PL.plan_log_fields(builtin(ints), ints))
        # A fused call reads its source in place: the copy settings leave its signature, not a separate call's.
        self.assertEqual(len({PL.effective_signature(dataclasses.replace(q, copy_block=b, copy_par_min=c), p)
                              for b in (16, 64) for c in (0, 1 << 30)}), 1)
        sep = dataclasses.replace(q, int8_dq="separate")
        self.assertEqual(len({PL.effective_signature(dataclasses.replace(sep, copy_block=b), p) for b in (16, 64)}), 2)
        # An override of the mode alone is not the built-in plan.
        self.assertNotEqual(PL.plan_log_fields(plan_of("int8_dq_fuse=0", p), p), PL.plan_log_fields(q, p))

    def test_the_rule_and_the_keys(self):
        self.assertEqual(int8.DQ_FUSE_MAX_M, 256)
        s4 = {"s4g": dict(group=128, scale_bytes=2), "s4one": dict(group=0, scale_bytes=2)}
        # Every route of the INT8 and s4 kernels: per-channel and per-group s8, s4 of groups and of one group, and
        # the GGML formats over theirs.
        for dtype in ("s8", "s8g", "s4g", "s4one", "q4_0", "q8_0", "q4_k"):
            for k in (512, 2048, 4096, 14336):
                for m in range(1, 265):
                    if dtype in s4:
                        p = Problem("s4", m, 4096, k, **dict(s4[dtype], group=s4[dtype]["group"] or k))
                    elif dtype == "s8g":
                        p = Problem("s8", m, 4096, k, int8_scheme="per_group")
                    else:
                        p = Problem(dtype, m, 4096, k)
                    rule = "shared" if 2 <= m <= 256 else "separate"
                    self.assertEqual(builtin(p).int8_dq, rule, p)
                    forced = 2 <= m <= 128
                    self.assertEqual(rules_off(p, int8_dq_fuse=0).int8_dq, "separate", p)
                    self.assertEqual(rules_off(p, int8_dq_fuse=1, int8_dq_fuse_max_m=128).int8_dq,
                                     "worker" if forced else "separate", p)
                    self.assertEqual(plan_of("int8_dq_fuse=2,int8_dq_fuse_max_m=128", p).int8_dq,
                                     "shared" if forced else "separate", p)
                    self.assertEqual(plan_of("int8_dq_fuse_max_m=0", p).int8_dq, "separate", p)
                    self.assertEqual(plan_of("int8_dq_fuse_max_m=16", p).int8_dq,
                                     rule if m <= 16 else "separate", p)
        # A source the call does not quantize, a transposed one and a float weight: none, whatever the keys say.
        forced = "int8_dq_fuse=2"
        for p in (Problem("s8", 8, 4096, 4096, src="s8"), Problem("s8", 8, 4096, 4096, trans_a=True),
                  Problem("bf16", 8, 4096, 4096)):
            self.assertEqual(plan_of(forced, p).int8_dq, "separate", p)
        # The team does not move it, and every mode keeps the plan's other fields.
        for threads in (1, 2, 7, 128):
            p = Problem("s8", 8, 4096, 4096, threads=threads)
            self.assertEqual(builtin(p).int8_dq, "shared", threads)
            self.assertEqual(dataclasses.replace(plan_of("int8_dq_fuse=1", p), int8_dq=builtin(p).int8_dq),
                             plan_of("", p))
        # A build without the keys quantizes first.
        before = type(SCHEMA)(dict(SCHEMA.doc, keys=[k for k in SCHEMA.doc["keys"]
                                                    if not k["name"].startswith("int8_dq_fuse")]), "before")
        self.assertEqual(PL.builtin_plan(Problem("s8", 8, 4096, 4096), UARCH, before).int8_dq, "separate")
        # A build whose schema lists no quantizers of the region (src_quants) takes the region on the per-channel
        # s8 route and the s4 routes alone, of a weight of no GGML format.
        self.assertEqual(SCHEMA.src_quants, ["per_token", "per_group", "per_token_u8"])
        per_token = type(SCHEMA)({k: v for k, v in SCHEMA.doc.items() if k != "src_quants"}, "per token")
        self.assertEqual(per_token.src_quants, [])
        for p, rule in ((Problem("s8", 8, 4096, 4096), "shared"),
                        (Problem("s8", 8, 4096, 4096, int8_scheme="per_group"), "separate"),
                        (Problem("s4", 8, 4096, 4096, group=128, scale_bytes=2), "shared"),
                        (Problem("s4", 8, 4096, 4096, group=4096, scale_bytes=2), "shared"),
                        (Problem("q4_0", 8, 4096, 4096), "separate"), (Problem("q8_0", 8, 4096, 4096), "separate"),
                        (Problem("q4_k", 8, 4096, 4096), "separate")):
            self.assertEqual(builtin(p).int8_dq, "shared", p)
            self.assertEqual(PL.builtin_plan(p, UARCH, per_token).int8_dq, rule, p)

    def test_the_mode_is_part_of_the_work(self):
        # Each mode is a plan of its own to the search, which tries every one and the problem's rows as the
        # bound; the features tell them apart.
        p = Problem("s8", 32, 4096, 4096)
        sp = C.Space(p, SCHEMA, DOMAINS8)
        cands = [sp.make({"int8_dq_fuse": v}) for v in (0, 1, 2)]
        self.assertEqual([c.plan.int8_dq for c in cands], ["separate", "worker", "shared"])
        self.assertEqual(sp.make({}).sig, cands[2].sig)
        self.assertEqual(len(C.unique(cands, sp)), 2)
        self.assertEqual([PL.plan_features(c.plan, p)["int8_dq"] for c in cands], [0.0, 1.0, 2.0])
        self.assertEqual(C.value_choices("int8_dq_fuse", p, SCHEMA), [0, 1, 2])
        self.assertEqual(C.value_choices("int8_dq_fuse_max_m", p, SCHEMA), [0, 32])
        large = Problem("s8", 96, 4096, 4096)
        self.assertEqual(C.Space(large, SCHEMA, DOMAINS8).make({"int8_dq_fuse_max_m": 96}).plan.int8_dq, "shared")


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
