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
"""The Q8_0 family module (plan/families/ggml/q8_0.py): its row of the table, its plans equal to those of its storage
format, s8, and its cases against its fixture."""

import dataclasses
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import plan_cases  # noqa: E402
from helpers import SCHEMA, UARCH, FamilyTable, LibraryPlans, ggml_twin_plans  # noqa: E402

from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.candidates import builtin_plan  # noqa: E402
from native_brgemm_tuning.export import match_block  # noqa: E402
from native_brgemm_tuning.plan import families  # noqa: E402
from native_brgemm_tuning.problems import MClass, Problem, Shape, problems_from_shapes  # noqa: E402


class TestLibraryPlans(LibraryPlans, unittest.TestCase):
    FAMILY = "q8_0"


class TestTable(FamilyTable, unittest.TestCase):
    """The family's row of the core's table (FAMILY: kNativeFamilyPlans); it has no keys yet."""

    FAMILY, KEY_COUNT = "q8_0", 0

    def test_its_row(self):
        row = PL.FAMILY["q8_0"]
        self.assertIs(families.q8_0.PLANS["q8_0"], row)
        # The INT8 row whole, every hook of it (tile_cols among them), but for its plan-line hook.
        int8 = PL.FAMILY["int8"]
        self.assertEqual(row._replace(plan_line_tile=int8.plan_line_tile), int8)
        self.assertIsNone(row.plan_line_tile)
        self.assertEqual(families.q8_0.BUILDS_ON, ("int8",))


class TestStorageTwin(unittest.TestCase):
    def test_its_plans_are_those_of_s8(self):
        self.assertGreater(ggml_twin_plans(self, "q8_0", "s8", {}), 0)


class TestOneBlock(unittest.TestCase):
    """A weight of one block over K (K 32, its group): the unpack leaves {1, N} weight scales, which
    decide_int8_call takes as per channel (NativeBrgemmGgml.AWeightOfOneGroupTakesTheSchemeOfItsScales), so its
    problem, plan and tuning-file filter are per channel; from two blocks on, per group."""

    def test_its_scheme_is_per_channel(self):
        p = Problem("q8_0", 8, 4096, 32)
        self.assertEqual((p.int8_scheme, p.group, p.scale_bytes), ("per_channel", 32, 2))
        self.assertEqual((Problem.parse(p.key()), Problem.from_dict(p.to_dict())), (p, p))
        self.assertEqual(Problem("q8_0", 8, 4096, 64).int8_scheme, "per_group")
        with self.assertRaises(ValueError):
            Problem("q8_0", 8, 4096, 32, int8_scheme="per_group")
        with self.assertRaises(ValueError):
            Problem("q8_0", 8, 4096, 64, int8_scheme="per_channel")
        # A shape of one block gives the same problem.
        shape = Shape("q8_0", 4096, 32, calls=1, m_hi=8, group=32)
        self.assertEqual(problems_from_shapes([shape], [MClass(2, 8, (8,))], threads=32), [p])

    def test_it_plans_and_matches_as_a_per_channel_s8_weight(self):
        def route(p):
            r = SCHEMA.route(p)
            return r.family, r.schemes, r.cls

        p = Problem("q8_0", 8, 4096, 32)
        s8 = Problem("s8", 8, 4096, 32)
        self.assertEqual(route(p), route(s8))
        self.assertIn("per_channel", SCHEMA.route(p).schemes)
        self.assertNotEqual(route(p), route(Problem("q8_0", 8, 4096, 64)))
        # But its calls quantize the source before the tile region.
        self.assertEqual(builtin_plan(p, UARCH, SCHEMA),
                         dataclasses.replace(builtin_plan(s8, UARCH, SCHEMA), int8_dq="separate"))
        self.assertEqual(match_block(p, 2, 8)["int8_scheme"], "per_channel")
        self.assertEqual(match_block(Problem("q8_0", 8, 4096, 64), 2, 8)["int8_scheme"], "per_group")

    def test_the_draw_holds_weights_of_one_block(self):
        cases = [c for c in plan_cases.ggml_cases() if c.dtype == "q8_0"]
        one = [c for c in cases if c.k == 32]
        self.assertGreater(len(one), 0)
        self.assertEqual({c.scheme for c in one}, {"per_channel"})
        self.assertEqual({c.scheme for c in cases if c.k > 32}, {"per_group"})
        for c in cases:
            self.assertEqual(c.problem().int8_scheme, c.scheme, c.line())


if __name__ == "__main__":
    unittest.main()
