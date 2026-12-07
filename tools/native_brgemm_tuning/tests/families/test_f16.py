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
                         ["tile_cols", "gemv_kernels", "plan_line_pass", "rows_reasons"])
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
        # Below f16_wide_min_m, or with N not whole tiles of 64, F16_PH tiles take one block.
        self.assertEqual(PL.builtin_plan(p.with_m(191), DOMAINS8, ph).nr, 32)
        self.assertEqual(PL.builtin_plan(Problem("f16", 256, 4128, 4096), DOMAINS8, ph).nr, 32)
        q = PL.heuristic_plan(p, DOMAINS8, PL.params_from_config({"f16_wide_min_m": 1 << 30}, ph), ph)
        self.assertEqual(q.nr, 32)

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
