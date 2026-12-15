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
"""The F16 family (plan/families/f16.py): the kernels the registry gives an f16 call (F16 or F16_PH), the
F16_PH tiles and passes, the alias rule of the widened rows, its fixture of each kernel family, its rows of
the table and its cases against its fixture."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plan_cases  # noqa: E402
from helpers import (FamilyTable, DOMAINS8, LibraryPlans, fixture_schema, with_kernels)  # noqa: E402

from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.plan import families  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402


class TestLibraryPlans(LibraryPlans, unittest.TestCase):
    FAMILY = "f16"


class TestTable(FamilyTable, unittest.TestCase):
    """The family's rows of the core's table (FAMILY: kNativeFamilyPlans) and its keys."""

    FAMILY, KEY_COUNT = "f16", 1

    def test_its_rows(self):
        family = families.f16
        row = PL.FAMILY["f16"]
        self.assertEqual((row.tall_cols, row.row_groups_any_team, row.alias_rows, row.domain_groups_by_rules),
                         (32, False, False, False))
        self.assertEqual([m for m in PL.FamilyPlan._fields[4:] if getattr(row, m) is not None],
                         ["plan_line_pass", "rows_reasons"])
        self.assertIs(family.PLANS["f16"], row)
        row = PL.FAMILY["f16_ph"]
        self.assertEqual((row.tall_cols, row.row_groups_any_team, row.alias_rows, row.domain_groups_by_rules),
                         (32, False, True, False))
        self.assertEqual([m for m in PL.FamilyPlan._fields[4:] if getattr(row, m) is not None],
                         ["tile_cols", "narrow_tiles", "gemv_kernels", "plan_line_pass", "rows_reasons"])
        self.assertIs(family.PLANS["f16_ph"], row)


class TestF16(unittest.TestCase):
    def test_the_registry_decides_the_kernels(self):
        ph, wide = with_kernels("f16_ph"), with_kernels("f16")
        p = Problem("f16", 256, 4096, 4096)
        self.assertEqual(PL.builtin_plan(p, DOMAINS8, wide).kind, "f16")
        q = PL.builtin_plan(p, DOMAINS8, ph)
        self.assertEqual((q.kind, q.nr), ("f16_ph", 64))
        self.assertIsNone(PL.validate_plan(q, p, ph))
        self.assertEqual(PL.plan_log_fields(q, p)["kernels"], "f16_ph")
        # F16_PH takes two blocks for single-call decode, M=32 and prefill.
        for m, nr in ((7, 32), (8, 64), (12, 64), (13, 32), (31, 32), (32, 64), (33, 32),
                      (64, 32), (128, 32), (191, 32), (192, 64)):
            self.assertEqual(PL.builtin_plan(p.with_m(m), DOMAINS8, ph).nr, nr, m)
        self.assertEqual(PL.builtin_plan(Problem("f16", 256, 4128, 4096), DOMAINS8, ph).nr, 32)
        q = PL.heuristic_plan(p, DOMAINS8, PL.params_from_config({"f16_wide_min_m": 1 << 30}, ph), ph)
        self.assertEqual(q.nr, 32)

    def test_explicit_f16_ph_width_rules(self):
        ph = with_kernels("f16_ph")
        for m, config, nr in ((8, {"f16_wide_min_m": 0}, 64), (8, {"f16_wide_min_m": 192}, 32),
                              (64, {"f16_wide_min_m": 8}, 64), (12, {"mr": 8}, 32),
                              (8, {"tall_rows": 8}, 64), (12, {"tall_rows": 8}, 32)):
            p = Problem("f16", m, 4096, 4096)
            q = PL.heuristic_plan(p, DOMAINS8, PL.params_from_config(config, ph), ph)
            self.assertEqual(q.nr, nr, (m, config))

    def test_wide_rows_need_enough_balanced_tiles(self):
        ph = with_kernels("f16_ph")
        for m in (12, 32):
            for n, threads, nr in ((2048, 32, 32), (4032, 32, 32), (4096, 32, 64), (4160, 32, 32),
                                   (4864, 32, 32), (4928, 32, 64), (5120, 32, 64), (2048, 16, 64)):
                with self.subTest(m=m, n=n, threads=threads):
                    p = Problem("f16", m, n, 4096, threads=threads)
                    self.assertEqual(PL.builtin_plan(p, DOMAINS8, ph).nr, nr)
        params = PL.params_from_config({"f16_wide_min_m": 8}, ph)
        for n in (2048, 4160):
            p = Problem("f16", 12, n, 4096, threads=32)
            self.assertEqual(PL.heuristic_plan(p, DOMAINS8, params, ph).nr, 64)

    def test_auto_wide_rows_use_call_width_and_planned_workers(self):
        ph = with_kernels("f16_ph")
        explicit = PL.params_from_config({"f16_wide_min_m": 1}, ph)
        balanced = PL.params_from_config({"schedule": "slice", "min_tiles_per_thread": 3}, ph)
        for m in (8, 32):
            with self.subTest(m=m, case="original-n"):
                p = Problem("f16", m, 4095, 4096, threads=32)
                self.assertEqual(PL.builtin_plan(p, DOMAINS8, ph).nr, 32)
                self.assertEqual(PL.heuristic_plan(p, DOMAINS8, explicit, ph).nr, 64)
            with self.subTest(m=m, case="effective-workers"):
                p = Problem("f16", m, 4928, 4096, threads=32)
                q = PL.heuristic_plan(p, DOMAINS8, balanced, ph)
                self.assertEqual((q.nr, q.threads), (32, 32))
            with self.subTest(m=m, case="row-blocks"):
                # The balance check counts the plan's row blocks: an mb pin of 4 rows gives several blocks of tiles.
                p = Problem("f16", m, 4928, 4096, threads=32)
                blocked = PL.params_from_config(
                    {"schedule": "slice", "min_tiles_per_thread": 3, "mb": 4, "makespan": 0}, ph)
                self.assertEqual(PL.heuristic_plan(p, DOMAINS8, blocked, ph).nr, 64)
        self.assertEqual(PL.builtin_plan(Problem("f16", 192, 4095, 4096), DOMAINS8, ph).nr, 64)

    def test_automatic_wide_tiles_hold_on_the_final_plan(self):
        # The automatic rule decides before the makespan rule, the schedule and the pins shape the grid: the plan
        # that results must still hold the wide tiles (busiest worker within 125% of the average, legal under
        # the call's pins), else the call is planned again narrow.
        ph = with_kernels("f16_ph")

        def plan(m, n, config):
            p = Problem("f16", m, n, 4096, threads=32)
            hp = PL.params_from_config(config, ph)
            q = PL.heuristic_plan(p, DOMAINS8, hp, ph)
            self.assertIsNone(PL.validate_plan(q, p, ph), config)
            return q

        with self.subTest(case="makespan"):
            # Two row blocks of 33 tiles pass the rule; the makespan rule re-blocks to three: 99 tiles on 32
            # workers is 129% of the average.
            q = plan(32, 2112, {"block_rows": 20, "min_tiles_per_thread": 3, "decode_m": 0, "schedule": "slice",
                                "cost_model": 0})
            self.assertEqual(q.nr, 32)
        with self.subTest(case="row-groups"):
            # One 12-row unit leaves all but one worker of each column group idle.
            q = plan(8, 4096, {"schedule": "row_groups", "col_groups": 16, "makespan": 0, "cost_model": 0})
            self.assertEqual(q.nr, 32)
        with self.subTest(case="col-groups-pin"):
            # The row groups of F16_PH take any column count: 80 wide tiles under 32 groups are legal, the pin stays.
            q = plan(8, 5120, {"col_groups": 32, "makespan": 0, "cost_model": 0})
            self.assertEqual((q.nr, q.col_groups), (64, 32))
        for m in (8, 32):
            for n in (4096, 5120, 10240):
                with self.subTest(case="default", m=m, n=n):
                    self.assertEqual(plan(m, n, {}).nr, 64)

    def test_f16_ph_passes_of_whole_blocks(self):
        ph = with_kernels("f16_ph")
        p = Problem("f16", 64, 4096, 4096)
        for kc in (300, 700, 1000):
            q = PL.heuristic_plan(p, DOMAINS8, PL.params_from_config({"kc": kc}, ph), ph)
            self.assertEqual(q.kc, kc // 256 * 256, kc)
        q = PL.heuristic_plan(p, DOMAINS8, PL.params_from_config({"kc": 100}, ph), ph)
        self.assertEqual(q.kc, 256)
        # The widening F16 kernels take any even K pass.
        f16 = with_kernels("f16")
        self.assertEqual(PL.heuristic_plan(p, DOMAINS8, PL.params_from_config({"kc": 300}, f16), f16).kc, 300)

    def test_alias_rule_skips_the_widened_rows(self):
        p = Problem("f16", 1024, 4096, 4096)
        f16, ph = with_kernels("f16"), with_kernels("f16_ph")
        self.assertEqual(PL.builtin_plan(p, DOMAINS8, f16).mr, 12)
        self.assertEqual(PL.builtin_plan(p, DOMAINS8, ph).mr, 8)


class TestFixtures(unittest.TestCase):
    def test_each_f16_kernel_family_has_a_fixture(self):
        # The f16 fixture plans f16 calls on the F16_PH kernels in its main set, on the F16 kernels in its nb set
        # (a machine without the F16_PH kernels, or ZENDNNL_MATMUL_NATIVE_F16_ACCUM=f32).
        f16 = plan_cases.load_fixture("f16")
        main, nb = f16["main"], f16["nb"]
        self.assertEqual(("f16" in main["kernels"], "f16_ph" in main["kernels"]), (True, True))
        self.assertEqual(("f16" in nb["kernels"], "f16_ph" in nb["kernels"]), (True, False))
        self.assertEqual(fixture_schema(main).kind_of("f16"), "f16_ph")
        self.assertEqual(fixture_schema(nb).kind_of("f16"), "f16")


if __name__ == "__main__":
    unittest.main()
