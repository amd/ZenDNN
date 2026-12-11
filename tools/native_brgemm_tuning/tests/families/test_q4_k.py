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
"""The Q4_K family module (plan/families/q4_k.py): its row of the table, its plans equal to those of its storage
format, s4, at its keys of the same rules, and its cases against its fixture."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import SCHEMA, FamilyTable, LibraryPlans, ggml_twin_plans  # noqa: E402

from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.plan import families  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402


class TestLibraryPlans(LibraryPlans, unittest.TestCase):
    FAMILY = "q4_k"


class TestTable(FamilyTable, unittest.TestCase):
    """The family's row of the core's table (FAMILY: kNativeFamilyPlans) and its keys."""

    FAMILY, KEY_COUNT = "q4_k", 2

    def test_its_row(self):
        row = PL.FAMILY["q4_k"]
        self.assertIs(families.q4_k.PLANS["q4_k"], row)
        self.assertEqual([m for m in PL.FamilyPlan._fields[4:] if getattr(row, m) is not None],
                         ["schedule_terms", "fields", "model_plan", "validate", "tile_terms", "signature",
                          "features"])
        self.assertEqual(families.q4_k.BUILDS_ON, ("int8",))


class TestStorageTwin(unittest.TestCase):
    def test_its_plans_are_those_of_s4_at_its_keys(self):
        # A Q4_K problem plans as the same problem of an s4 weight with int4's keys of the same rules.
        self.assertGreater(ggml_twin_plans(self, "q4_k", "s4", {"q4_k_l1_pct": "int4_l1_pct",
                                                                  "cm_q4_k_min_m": "cm_int4_min_m"}), 0)


class TestOneBlock(unittest.TestCase):
    def test_one_block_is_eight_groups(self):
        # A weight of one block (K 256) has {8, N} scales from the unpack: per group, on the group kernels.
        def route(p):
            r = SCHEMA.route(p)
            return r.family, r.schemes, r.cls

        p = Problem("q4_k", 8, 4096, 256)
        self.assertEqual((p.int8_scheme, p.group, p.int4_one_group), ("per_group", 32, False))
        self.assertEqual(route(p), route(Problem("s4", 8, 4096, 256, group=32)))


if __name__ == "__main__":
    unittest.main()
