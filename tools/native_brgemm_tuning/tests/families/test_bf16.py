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
"""The BF16 family (plan/families/bf16.py): its rules (tiles of several slabs, bf16_alias, bf16_narrow_n,
bf16_traversal, bf16_superblock, the schedule rules of its slices), the rules of its earlier builds, its
cost model's choices, the values its keys are searched at, its row of the table and its cases against
its fixture."""

import dataclasses
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plan_cases  # noqa: E402
from helpers import (FamilyTable, BEFORE_ANY_TEAM, BF16_SLABS, BOTH, DOMAINS16, DOMAINS32, DOMAINS8, EVERY_RULE, GRID, LARGE,  # noqa: E402
                     LibraryPlans, MS, OLDER, PASS, RULES_OFF, SCHEMA, SHAPES, SMALL, UARCH, bf16, changed_fields, only,
                     params, plan, plan_of, with_kernels)

from native_brgemm_tuning import candidates as C  # noqa: E402
from native_brgemm_tuning import cost as CM  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.plan import families  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402
from native_brgemm_tuning.schema import Uarch  # noqa: E402


class TestLibraryPlans(LibraryPlans, unittest.TestCase):
    FAMILY = "bf16"


class TestTable(FamilyTable, unittest.TestCase):
    """The family's rows of the core's table (FAMILY: kNativeFamilyPlans) and its keys."""

    FAMILY, KEY_COUNT = "bf16", 5

    def test_its_rows(self):
        family = families.bf16
        row = PL.FAMILY["bf16"]
        self.assertEqual((row.tall_cols, row.row_groups_any_team, row.alias_rows, row.domain_groups_by_rules),
                         (32, True, True, True))
        self.assertEqual([m for m in PL.FamilyPlan._fields[4:] if getattr(row, m) is not None],
                         ["k_passes", "schedule_terms", "schedule", "shape", "refine", "model_plan", "plan_line_pass",
                          "rows_reasons"])
        self.assertIs(family.PLANS["bf16"], row)


class TestBf16Rules(unittest.TestCase):
    """Tiles of several slabs (BF16's, and every other type's), the rules
    bf16_alias, bf16_narrow_n, bf16_traversal and bf16_superblock, as the library's rule tests state them."""

    def plan(self, text, m, n, k, dtype="bf16", uarch=SMALL, threads=32):
        return plan_of(text, Problem(dtype, m, n, k, threads=threads), uarch, SCHEMA)

    def test_one_domain_vocabulary_walk(self):
        # As NativeCostModel.OneDomainVocabularyWalkCases states them: a BF16 slice of a padded N from 8192 rows
        # whose output rows are not whole cache lines walks the columns of each row block on 31 and 32 threads
        # of a 32-core domain (N 30522 at K 128 and 768, the bf16 rows of half lines of N 30512, K 8192 on the
        # slice schedule); 33 threads (two domains: the blocks schedule), M 8191, the f32 rows of whole lines
        # of N 30512, K 8224, the switch off, a team of one 8-core or 16-core domain, one thread and no L3 keep
        # m_inner.
        def uarch(l3_mib, cores):
            return Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=l3_mib << 20, family_l3_cores=1,
                         l3_domain_cores=cores)

        cases = (
            ("vocabulary head at 32 threads", 16384, 30522, 128, 32, "", "bf16", LARGE, "slice", "n_inner"),
            ("31 threads", 16384, 30522, 768, 31, "", "bf16", LARGE, "slice", "n_inner"),
            ("8192 rows", 8192, 30522, 128, 31, "", "bf16", LARGE, "slice", "n_inner"),
            ("bf16 rows of half lines", 16384, 30512, 128, 32, "", "bf16", LARGE, "slice", "n_inner"),
            ("K 8192", 16384, 30522, 8192, 32, "schedule=slice", "bf16", LARGE, "slice", "n_inner"),
            ("33 threads", 16384, 30522, 128, 33, "", "bf16", LARGE, "blocks", "m_inner"),
            ("rows just below 8192", 8191, 30522, 128, 32, "", "bf16", LARGE, "slice", "m_inner"),
            ("f32 rows of whole lines", 16384, 30512, 128, 32, "", "f32", LARGE, "slice", "m_inner"),
            ("K above 8192", 16384, 30522, 8224, 32, "schedule=slice", "bf16", LARGE, "slice", "m_inner"),
            ("switch off", 16384, 30522, 128, 32, "bf16_traversal=0", "bf16", LARGE, "slice", "m_inner"),
            ("an 8-core domain", 16384, 30522, 128, 8, "", "bf16", SMALL, "slice", "m_inner"),
            ("a 16-core domain", 16384, 30522, 128, 16, "", "bf16", uarch(32, 16), "slice", "m_inner"),
            ("one thread", 16384, 30522, 128, 1, "", "bf16", LARGE, "slice", "m_inner"),
            ("no L3", 16384, 30522, 128, 32, "", "bf16", uarch(0, 32), "slice", "m_inner"),
        )
        for what, m, n, k, threads, pin, dst, u, schedule, want in cases:
            q = plan_of(pin, Problem("bf16", m, n, k, threads=threads, dst=dst), u, SCHEMA)
            got = "blocks" if q.unit_tiles > 0 else "row_groups" if q.col_groups > 0 else "slice"
            self.assertEqual((got, q.traversal), (schedule, want), what)

    def test_l2_panel_rule(self):
        # As NativeCostModel.PanelRuleCases states them: a BF16 slice that walks the columns of each row block on
        # a 32-core domain takes row blocks of the most whole calls whose source rows fit 75 percent of L2 over the
        # threads of one L2 (M 8192, N 1024 at 32 threads: 128 rows at K 3072, 96 at K 4096; M 4096, N 768,
        # K 3072 at 31 threads: 128; 48 at K 4096 with 16 physical cores, 64 at K 3072 on 64 threads of 32
        # physical cores); the 8- and 16-core domains, a pinned mb, K passes, the switch off, and the row groups
        # and blocks schedule of a pinned n_inner keep 192.
        smt16, smt32 = LARGE.with_overrides("physical_cores=16"), LARGE.with_overrides("physical_cores=32")
        mid = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1, l3_domain_cores=16)
        cases = (("K 3072", 8192, 1024, 3072, 32, "", LARGE, 128),
                 ("K 4096", 8192, 1024, 4096, 32, "", LARGE, 96),
                 ("31 threads", 4096, 768, 3072, 31, "", LARGE, 128),
                 ("16 cores for 32 threads", 8192, 1024, 4096, 32, "", smt16, 48),
                 ("32 cores for 64 threads", 8192, 1024, 3072, 64, "", smt32, 64),
                 ("64 cores for 64 threads", 8192, 1024, 3072, 64, "", LARGE.with_overrides("physical_cores=64"), 128),
                 ("8-core domains", 8192, 1024, 4096, 32, "schedule=slice", SMALL, 192),
                 ("a 16-core domain", 8192, 1024, 4096, 16, "", mid, 192),
                 ("16-core domains", 8192, 1024, 4096, 32, "schedule=slice", mid, 192),
                 ("mb pinned", 8192, 1024, 4096, 32, "mb=192", LARGE, 192),
                 ("K passes", 8192, 1024, 4096, 32, "kc=2048", LARGE, 192),
                 ("switch off", 8192, 1024, 4096, 32, "bf16_traversal=0", LARGE, 192),
                 ("blocks of a pinned n_inner", 8192, 1024, 4096, 32, "traversal=n_inner,schedule=blocks", LARGE, 192),
                 ("row groups of a pinned n_inner", 8192, 1024, 4096, 32, "traversal=n_inner,col_groups=16", LARGE,
                  192))
        for what, m, n, k, threads, pin, u, mb in cases:
            p = Problem("bf16", m, n, k, threads=threads)
            q = plan_of(pin, p, u, SCHEMA)
            self.assertEqual((q.traversal, q.mb), ("m_inner" if "bf16_traversal=0" in pin else "n_inner", mb), what)
            self.assertIsNone(PL.validate_plan(q, p, SCHEMA), what)

    def test_traversal_rule(self):
        # As NativeCostModel.TraversalRuleCases states them: each trigger at its bound and just
        # past it, on a slice (31 threads where no rule takes row groups, the
        # slice schedule, or 32 threads without the makespan, traffic and blocks rules), the ViT FFN
        # down projection, K at 8192 and above it, and the plans the rule
        # leaves at m_inner: decode rows, N above M (on the slice schedule), row groups, the blocks
        # schedule and its narrow-N case, no L3, the switch off.  m_inner pinned is the default the rule reads;
        # n_inner pinned stays.
        iso = "makespan=0,traffic_groups=0,blocks=0"
        no_l3 = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=0, family_l3_cores=1, l3_domain_cores=8)
        cases = (
            ("K up to 1024, 4 sources fill a domain", 4096, 4096, 1024, 31, "blocks=0", SMALL, "slice", "n_inner"),
            ("4 sources just short of a domain", 4096, 4096, 1022, 31, "blocks=0", SMALL, "slice", "m_inner"),
            ("source of 2 domains", 16384, 4096, 2048, 32, iso, SMALL, "slice", "n_inner"),
            ("source just short of 2 domains", 16368, 4096, 2048, 32, iso, SMALL, "slice", "m_inner"),
            ("N 2048 from 4096 rows", 4096, 2048, 2048, 32, iso, SMALL, "slice", "n_inner"),
            ("N 2048 below 4096 rows", 4064, 2048, 2048, 32, iso, SMALL, "slice", "m_inner"),
            ("N above 2048 at 4096 rows", 4096, 2080, 2048, 32, iso, SMALL, "slice", "m_inner"),
            ("ViT FFN down projection", 25088, 768, 3072, 31, "schedule=slice", SMALL, "slice", "n_inner"),
            ("K 8192", 16384, 4096, 8192, 31, "schedule=slice", SMALL, "slice", "n_inner"),
            ("K above 8192", 16384, 4096, 8224, 31, "schedule=slice", SMALL, "slice", "m_inner"),
            ("an LLM FFN down projection of K 18944", 16384, 3584, 18944, 31, "schedule=slice", SMALL, "slice",
             "m_inner"),
            ("decode rows", 128, 128, 16384, 31, "", SMALL, "slice", "m_inner"),
            ("N above M", 4096, 8192, 1024, 31, "schedule=slice", SMALL, "slice", "m_inner"),
            ("row groups of the traffic rule", 8192, 768, 3072, 31, "", SMALL, "row_groups", "m_inner"),
            ("blocks schedule", 2048, 768, 3072, 31, "", SMALL, "blocks", "m_inner"),
            ("narrow-N blocks schedule", 4096, 96, 1536, 16, "unit_tiles=1", SMALL, "blocks", "m_inner"),
            ("wide blocks schedule", 4096, 4096, 1024, 31, "", SMALL, "blocks", "m_inner"),
            ("no L3", 4096, 4096, 1024, 31, "", no_l3, "slice", "m_inner"),
            ("switch off", 4096, 4096, 1024, 31, "blocks=0,bf16_traversal=0", SMALL, "slice", "m_inner"),
            ("m_inner pinned", 4096, 4096, 1024, 31, "blocks=0,traversal=m_inner", SMALL, "slice", "n_inner"),
            ("n_inner pinned, switch off", 4096, 4096, 1024, 31, "blocks=0,bf16_traversal=0,traversal=n_inner",
             SMALL, "slice", "n_inner"),
        )
        for what, m, n, k, threads, pin, uarch, schedule, want in cases:
            q = self.plan(pin, m, n, k, uarch=uarch, threads=threads)
            got = "blocks" if q.unit_tiles > 0 else "row_groups" if q.col_groups > 0 else "slice"
            self.assertEqual((got, q.traversal), (schedule, want), what)

    def test_n_inner_slices_weigh_their_grid_in_their_order(self):
        # As NativeCostModel.NInnerSlicesWeighTheirGridInTheirOrder states it.
        m, n, k = 4096, 128, 1024

        def busiest(q):
            return PL.slice_makespan(PL.grid_of(q), m, max(1, q.threads), 0, PL.INT64_MAX, q.traversal)

        for threads in range(120, 129):
            q = self.plan("", m, n, k, threads=threads)
            self.assertEqual((q.col_groups, q.unit_tiles), (0, 0), threads)
            self.assertLessEqual(busiest(q) * q.threads * 100, PL.grid_work(q, m, 0) * 105, threads)
        at125, at126 = (self.plan("", m, n, k, threads=t) for t in (125, 126))
        self.assertEqual(at126.traversal, "n_inner")
        self.assertLessEqual(busiest(at126), busiest(at125))

    def test_superblock_rule(self):
        # As NativeCostModel.SuperblockRuleCases states them: a superblock of sb_kib KiB of source rows,
        # at least one row block, at K 11008 and 4096 over a source larger than an L3 domain, on the slice
        # schedule (the traffic rule takes row groups there), and with a smaller sb_kib; over a source that
        # fits a domain, where a domain's share of the weight and one
        # superblock fit half of its L3, at the bound where one superblock takes every row block and just
        # past it, and where they do not fit; and the plans the rule leaves without, each of which takes
        # superblocks without its condition: decode rows (two), n_inner (21, at 32 threads below), the
        # blocks schedule (ten); and row groups, one column tile and the switch off.
        cases = (
            ("K 11008: three row blocks", 16384, 4096, 11008, "schedule=slice", 3),
            ("K 4096: ten row blocks", 16384, 32000, 4096, "schedule=slice", 10),
            ("sb_kib 3072: two row blocks", 16384, 32000, 4096, "schedule=slice,sb_kib=3072", 2),
            ("sb_kib 1: one row block", 16384, 32000, 4096, "schedule=slice,sb_kib=1", 1),
            ("a weight that stays: five of six row blocks", 1152, 2048, 4096, "sb_kib=7680,mb=192", 5),
            ("a weight that stays: five row blocks in all", 960, 2048, 4096, "sb_kib=7680,mb=192", 0),
            ("a weight that stays: one superblock at the default", 1152, 2048, 4096, "", 0),
            ("a weight over half of L3", 1152, 32000, 4096, "sb_kib=7680", 0),
            ("decode rows", 128, 2048, 4096, "mb=16,sb_kib=256", 0),
            ("row groups of the traffic rule", 8192, 768, 3072, "", 0),
            ("blocks schedule", 16384, 32000, 4096, "schedule=blocks", 0),
            ("one column tile", 16384, 32, 4096, "", 0),
            ("switch off", 16384, 32000, 4096, "schedule=slice,bf16_superblock=0", 0),
        )
        for what, m, n, k, pin, want in cases:
            self.assertEqual(self.plan(pin, m, n, k, threads=31).sb_blocks, want, what)
        q = self.plan("makespan=0,traffic_groups=0,blocks=0", 16384, 4096, 2048, threads=32)
        self.assertEqual((q.traversal, q.sb_blocks), ("n_inner", 0), "n_inner of the traversal rule")
        # The narrow-N blocks schedule, which a slice the rule gave superblocks turns into, keeps none.
        q = self.plan("", 2048, 256, 4096, threads=32)
        self.assertEqual((q.unit_tiles, q.sb_blocks), (1, 0))

    def test_small_weight_and_l1_pass_bounds(self):
        # As NativeCostModel.SmallWeightAndL1PassBounds states them: BF16 L1 passes up to decode_m rows only
        # (M 256: one pass of all of K 4864); the slice of a weight of twice L2 (N 512, K 2048 at M 8192)
        # and the traffic rule's row groups just past it (N 544), and past K 2048 (N 256, K 2080).
        self.assertEqual(self.plan("", 256, 896, 4864, threads=8).kc, 4864)
        for n, k, want in ((512, 2048, 0), (544, 2048, 8), (256, 2048, 0), (256, 2080, 8)):
            q = self.plan("", 8192, n, k, threads=32)
            self.assertEqual((q.col_groups, q.unit_tiles), (want, 0), (n, k))

    def test_traffic_rule_keeps_domain_row_groups_for_any_team(self):
        # As NativeCostModel.TrafficRuleKeepsDomainRowGroupsForAnyTeam states it: over a weight larger
        # than the L3 share, row groups of a domain's 8 threads at 32 and 31 threads and over 511 column
        # tiles, none sliced into superblocks.
        for n, threads in ((16384, 32), (16384, 31), (16352, 32), (16352, 31)):
            q = self.plan("", 4096, n, 4096, threads=threads)
            self.assertEqual((q.col_groups, q.sb_blocks), (8, 0), (n, threads))

    def test_uneven_team_row_group_rule(self):
        # As NativeCostModel.UnevenTeamRowGroupRuleCases states them: on an L3 share of 32 MiB, a BF16
        # weight of half the share and just above a third of it at 31 threads and at 12, bands of rows of
        # two and a half blocks a group, of block_rows and of a pinned mb; bands just short of them, a
        # weight of a third of the share, 32 threads, 7 and the switch off keep the slice.
        cases = (
            ("weight of half the share", 4096, 8192, 1024, 31, "", 8),
            ("weight just above a third of the share", 4096, 4096, 1376, 31, "", 8),
            ("12 threads", 4096, 8192, 1024, 12, "", 8),
            ("bands of two and a half blocks", 1860, 8192, 1024, 31, "", 8),
            ("bands of two and a half pinned blocks", 3720, 8192, 1024, 31, "mb=384", 8),
            ("bands just short of two and a half blocks", 1856, 8192, 1024, 31, "", 0),
            ("bands just short of two and a half pinned blocks", 3712, 8192, 1024, 31, "mb=384", 0),
            ("weight of a third of the share", 4096, 4096, 1360, 31, "", 0),
            ("32 threads", 4096, 8192, 1024, 32, "", 0),
            ("7 threads", 4096, 8192, 1024, 7, "", 0),
            ("switch off", 4096, 8192, 1024, 31, "traffic_groups=0", 0),
            ("column tiles that split evenly over the team", 16384, 3584, 3584, 28, "", 0),
            ("column tiles that split evenly at 12 threads", 8192, 3072, 3072, 12, "", 0),
            ("weight of an L3 domain", 4096, 8192, 2048, 31, "", 8),
            ("weight just above an L3 domain", 4096, 8192, 2080, 31, "", 0),
            ("weight above the share of l3_pct 50, within the domain", 4096, 8192, 1536, 31, "l3_pct=50", 8),
        )
        for what, m, n, k, threads, pin, want in cases:
            q = self.plan(pin, m, n, k, threads=threads)
            self.assertEqual((q.col_groups, q.unit_tiles), (want, 0), what)

    def test_padded_n_blocks_rule(self):
        # As NativeCostModel.PaddedNBlocksRuleCases states them, where Problem pads N to its blocks: the
        # vocabulary head of N 30522 at 31 and 32 threads, from 8192 rows, and an output just above twice
        # the 32 MiB share; rows just below 8192, an output of twice the share, one column tile, a small
        # weight, N a multiple of 32, a team of one domain and the switch off keep the slice, and an f32
        # output whose rows are whole cache lines too.
        cases = (
            ("vocabulary head", 16384, 30522, 128, 31, "", True),
            ("vocabulary head at 32 threads", 16384, 30522, 128, 32, "", True),
            ("8192 rows", 8192, 30522, 768, 31, "", True),
            ("output just above twice the share", 8192, 4097, 768, 31, "", True),
            ("rows just below 8192", 8191, 30522, 768, 31, "", False),
            ("output of twice the share", 8192, 4065, 768, 31, "", False),
            ("one column tile", 1327104, 16, 16, 31, "", False),
            ("a small weight", 1327104, 40, 144, 32, "", False),
            ("output of twice the share at the call's N, above it at the padded N", 8200, 4091, 768, 31, "", False),
            ("N a multiple of 32", 16384, 30528, 128, 31, "", False),
            ("a team of one domain", 16384, 30522, 128, 8, "", False),
            ("switch off", 16384, 30522, 128, 31, "blocks=0", False),
        )
        for what, m, n, k, threads, pin, want in cases:
            self.assertEqual(self.plan(pin, m, n, k, threads=threads).unit_tiles > 0, want, what)
        rows = [plan_of("", Problem("bf16", 16384, 30512, 128, threads=31, dst=dst), SMALL, SCHEMA)
                for dst in ("bf16", "f32")]
        self.assertEqual([q.unit_tiles > 0 for q in rows], [True, False])

    def test_pinned_row_groups_of_any_team(self):
        # A pinned col_groups that does not divide the team takes the grid of the built-in plan that has it
        # (M 4096, N 512 at 31 threads: groups of 8, 132-row blocks).
        q = self.plan("", 4096, 512, 4096, threads=31)
        r = self.plan("col_groups=8", 4096, 512, 4096, threads=31)
        self.assertEqual((q.col_groups, q.mb), (8, 132))
        self.assertEqual((r.col_groups, r.mb, r.nr, r.mr), (q.col_groups, q.mb, q.nr, q.mr))

    def test_wide_tiles(self):
        for pack in (32, 64):
            p = Problem("bf16", 64, 4096, 4096, pack_nr=pack)
            for nr in (64, 128):
                r = PL.resolve(p, {"nr": nr}, SMALL, SCHEMA)
                self.assertTrue(r.applied, (pack, nr, r.reason))
                self.assertEqual((r.plan.nr, r.plan.mr, r.plan.n_tiles), (nr, 12, 4096 // nr))
                self.assertIsNone(PL.validate_plan(r.plan, p, SCHEMA))
        self.assertFalse(PL.resolve(Problem("bf16", 64, 4096, 4096), {"nr": 64}, SMALL, OLDER).applied)

    def test_wide_tiles_on_pack_blocks(self):
        # Each 32-column slab of a wide tile lies inside one pack block: blocks of whole slabs.
        for pack, legal in ((16, False), (48, False), (64, True), (128, True)):
            p = Problem("bf16", 64, 384, 4096, pack_nr=pack)
            for nr in (64, 128):
                self.assertEqual(PL.slab_tile_width("bf16", nr, pack), legal, (pack, nr))
                r = PL.resolve(p, {"nr": nr}, SMALL, SCHEMA)
                self.assertEqual(r.applied, legal, (pack, nr, r.reason))
                q = dataclasses.replace(PL.resolve(p, {"nr": 16}, SMALL, SCHEMA).plan, nr=nr, n_tiles=384 // nr)
                q = dataclasses.replace(q, scratch_floats=PL.scratch_floats(q, p))
                self.assertEqual(PL.validate_plan(q, p, SCHEMA) is None, legal, (pack, nr))

    def test_alias_rows(self):
        # Above decode_m, BF16 source rows of K a multiple of 2048 take bf16_alias_mr rows per call.
        self.assertEqual(self.plan(RULES_OFF, 4096, 4096, 4096).mr, 12)
        self.assertEqual(self.plan("", 4096, 4096, 4096).mr, 8)
        self.assertEqual(self.plan("", 1031, 4096, 14336).mr, 8)
        self.assertEqual(self.plan("", 4096, 4096, 6656).mr, 12)
        self.assertEqual(self.plan("", 128, 4096, 4096).mr, 12)
        self.assertEqual(self.plan("", 4096, 4096, 4096, "s8").mr, self.plan(RULES_OFF, 4096, 4096, 4096, "s8").mr)
        self.assertEqual(self.plan("bf16_alias=0", 4096, 4096, 4096).mr, 12)
        self.assertEqual(self.plan("bf16_alias_mr=6", 4096, 4096, 4096).mr, 6)
        # A build without the rule.
        self.assertEqual(plan_of("", Problem("bf16", 4096, 4096, 4096), SMALL, OLDER).mr, 12)

    def test_narrow_n(self):
        # 32 threads over 8-core domains are 4 domains.
        self.assertEqual(self.plan(RULES_OFF, 4096, 64, 2560).nr, 32)
        n64 = self.plan("", 4096, 64, 2560)
        self.assertEqual((n64.nr, n64.n_tiles), (64, 1))
        self.assertEqual(n64, self.plan("nr=64", 4096, 64, 2560))
        self.assertEqual(self.plan("", 4096, 192, 2560).nr, 64)
        self.assertEqual(self.plan("", 4096, 128, 2560).nr, 128)
        self.assertEqual(self.plan("", 2048, 128, 4096).nr, 64)
        for m, n, k in ((1031, 128, 4096), (2048, 256, 4096), (4096, 512, 2560), (768, 128, 4096)):
            self.assertEqual(self.plan("", m, n, k).nr, 32, (m, n, k))
        rg = self.plan("", 4096, 64, 20480)
        self.assertEqual((rg.nr, rg.col_groups), (32, 2))
        self.assertEqual(self.plan("", 4096, 64, 2560, uarch=LARGE).nr, 32)
        self.assertEqual(self.plan("bf16_narrow_n=0", 4096, 64, 2560).nr, 32)
        self.assertEqual(self.plan("bf16_narrow_n_min_m=4097", 4096, 64, 2560).nr, 32)
        self.assertEqual(self.plan("", 4096, 64, 2560, "s8").nr, 32)
        # The domains are those of the team: 16 threads are 2, 64 threads 8.
        for n, threads, nr in ((64, 16, 64), (128, 16, 32), (256, 64, 128), (512, 64, 32), (64, 8, 32)):
            self.assertEqual(self.plan("", 4096, n, 2560, threads=threads).nr, nr, (n, threads))
        for m, n, k in ((4096, 64, 2560), (4096, 192, 2560), (4096, 128, 2560), (2048, 128, 4096)):
            p = Problem("bf16", m, n, k)
            self.assertIsNone(PL.validate_plan(self.plan("", m, n, k), p, SCHEMA))

    def test_each_rule_changes_only_its_fields(self):
        rules = ((only("bf16_alias"), set(GRID + PASS + ("scratch_floats",))),
                 (only("bf16_narrow_n"), set(GRID + PASS + ("col_groups", "scratch_floats"))),
                 (only("bf16_traversal"), {"traversal"}),
                 (only("bf16_superblock"), {"sb_blocks"}))
        changed = {r: 0 for r, _ in rules}
        for uarch in (SMALL, LARGE):
            for threads in (8, 32, 64):
                for n, k in SHAPES + ((64, 2560), (128, 2560), (192, 2048)):
                    for m in MS:
                        for dtype in ("bf16", "s8"):
                            p = Problem(dtype, m, n, k, threads=threads)
                            base = plan_of(RULES_OFF, p, uarch, SCHEMA)
                            for text, fields in rules:
                                # The column walk also sizes its row blocks to L2 on a large L3 domain.
                                if text == only("bf16_traversal") and uarch is LARGE:
                                    fields = fields | set(GRID + ("scratch_floats",))
                                diff = changed_fields(plan_of(text, p, uarch, SCHEMA), base)
                                self.assertLessEqual(diff, fields, (text, p))
                                changed[text] += bool(diff)
                            q = plan_of("", p, uarch, SCHEMA)
                            self.assertEqual(q, plan_of(EVERY_RULE, p, uarch, SCHEMA), p)
                            self.assertIsNone(PL.validate_plan(q, p, SCHEMA), p)
        self.assertTrue(all(changed.values()), changed)

    def test_wide_rule(self):
        # As NativeCostModel.WideBf16TakesBlocksOfTwoTiles states it: a BF16 slice of 4096 to 16383 rows,
        # N above 3072 up to 4096 in whole blocks and K of 512 to 1024 takes the blocks schedule in units of two
        # column tiles on teams of two to four 8-core domains (12, 31 and 32 threads; M 16383 at K 512, where
        # K 1024 takes the traffic rule's row groups); not past each bound, at a padded N, over a domain's share
        # of the source above its L3 share (M 16383 at 32 threads: l3_pct 12, where 13 takes them), on one
        # domain, on 33 and 64 threads of 8-core domains, on 16-core and 32-core domains or with the blocks rule
        # off.  N 3072 takes the slice blocks rule's units of one tile.
        for m, n, k, threads in ((4096, 4096, 1024, 31), (4096, 4096, 1024, 32), (8192, 4096, 1024, 31),
                                 (8192, 3104, 1024, 32), (8192, 4096, 512, 31), (16383, 4096, 512, 31),
                                 (16383, 4096, 512, 32), (4096, 4096, 1024, 12)):
            q = self.plan("", m, n, k, threads=threads)
            self.assertEqual((q.unit_tiles, q.col_groups), (2, 0), (m, n, k, threads))
            self.assertIsNone(PL.validate_plan(q, Problem("bf16", m, n, k, threads=threads), SCHEMA))
            self.assertEqual(self.plan("blocks=0", m, n, k, threads=threads).unit_tiles, 0, (m, n, k, threads))
        for m, n, k, threads in ((4095, 4096, 1024, 31), (16384, 4096, 1024, 31), (4096, 4128, 1024, 31),
                                 (4096, 4096, 1026, 31), (8192, 4096, 510, 31), (4096, 4090, 1024, 31),
                                 (4096, 4096, 1024, 8), (16384, 4096, 512, 31), (4096, 4096, 1024, 33),
                                 (4096, 4096, 1024, 64)):
            self.assertEqual(self.plan("", m, n, k, threads=threads).unit_tiles, 0, (m, n, k, threads))
        self.assertEqual(self.plan("", 4096, 3072, 1024, threads=31).unit_tiles, 1)
        self.assertEqual(self.plan("", 4096, 4096, 1024, uarch=LARGE, threads=63).unit_tiles, 0)
        self.assertEqual([self.plan("l3_pct=%d" % pct, 16383, 4096, 512).unit_tiles for pct in (12, 13)], [0, 2])
        mid = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1, l3_domain_cores=16)
        for threads in (32, 64):
            self.assertEqual(self.plan("", 4096, 4096, 1024, uarch=mid, threads=threads).unit_tiles, 0, threads)


class TestEarlierBuilds(unittest.TestCase):
    """A schema without ANY_TEAM_KEY is of a build before BF16 row groups of any team: its plans and its
    verdicts are that build's."""

    @staticmethod
    def plan(schema, text, m, n, k, uarch=SMALL, threads=32):
        return plan_of(text, Problem("bf16", m, n, k, threads=threads), uarch, schema)

    def test_bf16_row_groups_divide_team_and_tiles(self):
        # The row-group schedule at 31 threads on 8-core domains: groups of 8, the last of 7, where a build
        # with them gives them; the dividing groups (gcd of 128 column tiles, 31 threads and 8) of before;
        # whose verdict rejects the groups of 8.
        q = self.plan(SCHEMA, "schedule=row_groups", 4096, 4096, 1024, threads=31)
        self.assertEqual(q.col_groups, 8)
        self.assertEqual(self.plan(BEFORE_ANY_TEAM, "schedule=row_groups", 4096, 4096, 1024, threads=31).col_groups, 1)
        p = Problem("bf16", 4096, 4096, 1024, threads=31)
        self.assertIsNone(PL.validate_plan(q, p, SCHEMA))
        self.assertIsNotNone(PL.validate_plan(q, p, BEFORE_ANY_TEAM))

    def test_slice_blocks_take_n_from_384_on_every_domain(self):
        # M 2048, N 576 at 63 threads on 32-core domains: the slice where N starts at 768, the blocks of
        # the build before.
        self.assertEqual(self.plan(SCHEMA, "", 2048, 576, 2048, uarch=LARGE, threads=63).unit_tiles, 0)
        self.assertGreater(self.plan(BEFORE_ANY_TEAM, "", 2048, 576, 2048, uarch=LARGE, threads=63).unit_tiles, 0)

    def test_none_of_the_later_rules(self):
        # The row groups of a team that is not a multiple of the domain, the blocks of a padded N, the slice of
        # a small weight, the one-domain column walk of a padded N, the 8-row calls of few column tiles and the
        # L2 panel of a column walk on a 32-core domain are the build's with the key; before, the slice, the
        # slice, the traffic rule's row groups, m_inner, 12-row calls and 192-row blocks.
        for shape, threads, uarch, field, now, before in (
                ((4096, 8192, 1024), 31, SMALL, "col_groups", 8, 0),
                ((16384, 30522, 128), 31, SMALL, "unit_tiles", True, False),
                ((100352, 128, 1024), 32, SMALL, "col_groups", 0, 4),
                ((16384, 30522, 128), 32, LARGE, "traversal", "n_inner", "m_inner"),
                ((4096, 768, 768), 32, LARGE, "mr", 8, 12),
                ((8192, 1024, 4096), 32, LARGE, "mb", 96, 192)):
            got = [getattr(self.plan(s, "", *shape, uarch=uarch, threads=threads), field)
                   for s in (SCHEMA, BEFORE_ANY_TEAM)]
            if field == "unit_tiles":
                got = [g > 0 for g in got]
            self.assertEqual(got, [now, before], (shape, field))

    def test_wide_slice_blocks_of_two_tiles(self):
        # M 4096 and 8192, N 4096, K 1024 at 31 and 32 threads on 8-core domains: the blocks of two column
        # tiles of the build with the key, whose native_planner.cpp takes the rule without a schema; the
        # slice of the build before.
        for m in (4096, 8192):
            for threads in (31, 32):
                self.assertEqual(self.plan(SCHEMA, "", m, 4096, 1024, threads=threads).unit_tiles, 2, (m, threads))
                self.assertEqual(self.plan(BEFORE_ANY_TEAM, "", m, 4096, 1024, threads=threads).unit_tiles, 0,
                                 (m, threads))

    def test_dump_line_without_sb_blocks(self):
        p = Problem("bf16", 4096, 4096, 1024, threads=31)
        q = PL.builtin_plan(p, SMALL, SCHEMA)
        self.assertIn(" sb_blocks=", plan_cases.plan_line(p, q, True))
        line = plan_cases.plan_line(p, q, True, sb=False)
        self.assertNotIn("sb_blocks", line)
        self.assertIn("traversal=%s scratch=" % q.traversal, line)


class TestBf16Choices(unittest.TestCase):
    def test_short_rows_of_few_column_tiles(self):
        # As NativeCostModel.ShortRowsOfFewColumnTiles states it: a BF16 plan of fewer column tiles than threads
        # above decode rows takes 8 rows per call on the 32-core domains (M 4096, N 768, K 768 at 32 threads,
        # 24 column tiles), whatever cm_short_rows, cm_tall_pct and domain_threads set; it keeps the rules'
        # rows at K 128, over the K passes of the rules' plan (M 256, N 512, K 197951 at 31 threads; K 8194
        # where K 8190 takes one pass), where the busiest worker would take more work (M 2048, N 512 at 31
        # threads), at decode rows (M 128), on the 8- and 16-core domains whatever cm_tall_pct and
        # domain_threads set, with mr pinned and without the cost model.
        def rows(u, m, n, k, threads=32, text=""):
            return plan(u, bf16(m, n, k, threads), text).mr

        self.assertEqual(rows(DOMAINS32, 4096, 768, 768, text="cost_model=0"), 12)
        for text in ("", "cm_short_rows=1", "cm_short_rows=12", "cm_tall_pct=0", "cm_tall_pct=1,cm_gain_pct=100",
                     "domain_threads=8"):
            self.assertEqual(rows(DOMAINS32, 4096, 768, 768, text=text), 8, text)
        for m, n, k, threads, want in ((4096, 768, 128, 32, 12), (4096, 768, 160, 32, 8),
                                       (256, 512, 197951, 31, 12), (4096, 768, 8194, 32, 12),
                                       (4096, 768, 8190, 32, 8), (2048, 512, 768, 31, 12), (2048, 512, 768, 32, 8),
                                       (128, 512, 768, 32, 12), (256, 512, 768, 32, 8)):
            p = bf16(m, n, k, threads)
            self.assertEqual(plan(DOMAINS32, p).mr, want, (m, n, k, threads))
            if want == 12:
                self.assertEqual(plan(DOMAINS32, p), plan(DOMAINS32, p, "cost_model=0"), (m, n, k, threads))
        for u, threads in ((DOMAINS8, 32), (DOMAINS16, 32), (DOMAINS16, 16)):
            n = 768 if threads == 32 else 384
            for text in ("", "cm_tall_pct=25", "domain_threads=32"):
                self.assertEqual(rows(u, 4096, n, 768, threads, text), 12, (u.l3_domain_cores, threads, text))
        self.assertEqual(rows(DOMAINS32, 4096, 768, 768, text="mr=12"), 12)

    def test_memory_rate_follows_the_l3_domain(self):
        self.assertEqual(plan(DOMAINS8, bf16(16, 151936, 2048)).mr, 12)
        self.assertEqual(plan(DOMAINS32, bf16(16, 151936, 2048)).mr, 8)
        self.assertEqual(plan(DOMAINS8, bf16(16, 151936, 2048), "cm_mem_cycles=424").mr, 8)

    def test_link_fills_the_idle_of_long_streams(self):
        for threads in (32, 64):
            self.assertEqual(plan(DOMAINS8, bf16(16, 2560, 9216, threads)).mr, 8)
            p = bf16(16, 248320, 4096, threads)
            self.assertEqual(plan(DOMAINS8, p), plan(DOMAINS8, p, "cost_model=0"))
            self.assertEqual(plan(DOMAINS32, p).mr, 8)
        for text in ("cm_stream_cycles=1048576", "cm_sync_tiles=1048576"):
            self.assertEqual(plan(DOMAINS8, bf16(16, 248320, 4096), text).mr, 8, text)

    def test_row_groups_keep_a_pinned_row_unit(self):
        p = bf16(55, 2560, 4096)
        q = plan(DOMAINS32, p)
        self.assertEqual((q.col_groups, q.mr, q.row_unit), (16, 8, 8))
        for unit in (1, 4):
            r = plan(DOMAINS32, p, "row_unit=%d" % unit)
            self.assertEqual((r.col_groups, r.mr, r.row_unit), (16, 8, unit))
            self.assertIsNone(PL.validate_plan(r, p, SCHEMA))
        # The auto value of row_unit is 12: setting it is leaving it unset.
        self.assertEqual(plan(DOMAINS32, p, "row_unit=12"), q)
        self.assertEqual(C.canonical({"row_unit": 12, "nr": 16}, SCHEMA, "bf16"), {"nr": 16})
        self.assertEqual(C.builtin_value(SCHEMA.key("row_unit")), 12)

    def test_uneven_row_groups_are_priced_as_the_partition_splits_them(self):
        """(NativeCostModel.UnevenRowGroupsArePricedAsThePartitionSplitsThem) The busiest worker of row groups that
        do not divide the team or the column tiles computes as the busiest of the slice of its group's rows and
        threads, not as the slice of the team."""
        hp = params()

        def pinned(m, threads, groups):
            p = bf16(m, 480, 4096, threads)
            q = plan(DOMAINS8, p, "cost_model=0,mb=12,col_groups=%d" % groups)
            self.assertEqual(q.col_groups, groups)
            return q, CM.plan_cost(q, p, DOMAINS8, hp, SCHEMA)

        for m, threads, groups, rows, team in ((96, 8, 4, 48, 4), (96, 8, 5, 60, 5), (96, 7, 4, 48, 3)):
            q, cost = pinned(m, threads, groups)
            s, slice_cost = pinned(rows, team, 0)
            self.assertEqual(s.mb, q.mb)
            self.assertEqual(cost.core, slice_cost.core, (threads, groups))
        self.assertGreater(pinned(96, 7, 4)[1].core, pinned(96, 7, 0)[1].core)

    def test_odd_teams_weigh_two_row_groups_of_their_halves(self):
        """(NativeCostModel.OddTeamsWeighTwoRowGroupsOfTheirHalves) 7 threads over N 256, K 4096, M 100 take row
        groups of 4 and 3 on the 8-core domains, which the rules leave a slice."""
        p = bf16(100, 256, 4096, 7)
        self.assertEqual(plan(DOMAINS8, p).col_groups, 4)
        self.assertEqual(plan(DOMAINS8, p, "cost_model=0").col_groups, 0)
        hp = params()
        self.assertTrue(PL.row_groups_split(100, 12, 4, 7, hp))
        self.assertEqual(PL.row_groups_split(100, 12, 2, 4, hp), PL.row_groups_split(100, 12, 3, 6, hp))
        self.assertFalse(PL.row_groups_split(100, 12, 0, 7, hp))
        self.assertFalse(PL.row_groups_split(24, 12, 2, 3, hp))

    def test_the_model_needs_its_switch(self):
        for u in BOTH:
            p = bf16(16, 151936, 2048)
            self.assertEqual(plan(u, p, "cost_model=0"), PL.rules_plan(p, u, params(), SCHEMA))

    def test_short_blocks_need_a_longer_k_where_one_core_streams_slower(self):
        # The M 32 lm_heads of K 1536 and 2048 keep their K passes on the 32-thread domains at 32
        # threads and take the M blocks on the 8- and 16-thread ones; cm_block_k=0 or a lifted
        # limit give them back, and K 2560 takes them.  Teams of 8 to 28 and of 48 threads, and f16
        # plans, take the plan of no bound: the blocks at 16 threads for N 128256, K 2048.
        heads = ((262144, 1536), (151936, 2048), (128256, 2048))
        for n, k in heads:
            for threads in (8, 16, 24, 28, 48):
                p = bf16(32, n, k, threads)
                self.assertEqual(plan(DOMAINS32, p), plan(DOMAINS32, p, "cm_block_k=0"), (n, k, threads))
        t16 = plan(DOMAINS32, bf16(32, 128256, 2048, 16))
        self.assertEqual((t16.mb, t16.kc), (6, 2048))
        unbounded = params("cm_block_k=0")
        for kind in ("f16_ph", "f16"):
            schema = with_kernels(kind)
            for n, k in heads:
                p = Problem("f16", 32, n, k)
                f = PL.heuristic_plan(p, DOMAINS32, params(), schema)
                self.assertEqual(f, PL.heuristic_plan(p, DOMAINS32, unbounded, schema), (kind, n, k))
                if kind == "f16_ph" and n != 128256:
                    self.assertEqual((f.kind, f.mb, f.kc), ("f16_ph", 6, k), (n, k))
        for n, k in ((262144, 1536), (151936, 2048)):
            p = bf16(32, n, k)
            q = plan(DOMAINS32, p)
            self.assertEqual(q.mb, 32, (n, k))
            self.assertLess(q.kc, k, (n, k))
            for u in (DOMAINS8, DOMAINS16):
                b = plan(u, p)
                self.assertEqual((b.mb, b.kc), (6, k), (n, k, u.l3_domain_cores))
            for lift in ("cm_block_k=0", "cm_stream_cycles=424"):
                b = plan(DOMAINS32, p, lift)
                self.assertEqual((b.mb, b.kc), (6, k), (n, k, lift))
                self.assertIsNone(PL.validate_plan(b, p, SCHEMA), (n, k, lift))
        r = plan(DOMAINS32, bf16(32, 262144, 2560))
        self.assertEqual((r.mb, r.kc), (6, 2560))
        self.assertEqual(plan(DOMAINS32, bf16(32, 262144, 2560), "cm_block_k=2560").mb, 32)


class TestBf16RuleSpace(unittest.TestCase):
    def test_wide_widths_and_rule_values(self):
        b, s = Problem("bf16", 4096, 4096, 4096), Problem("s8", 4096, 4096, 4096)
        self.assertEqual(C.value_choices("nr", b, SCHEMA), [16, 32, 64, 128])
        self.assertEqual(C.value_choices("nr", b, OLDER), [16, 32])
        # Every type searches tiles of 64 and 128 columns where the build has them; a build with BF16's
        # only gives the others 16 and 32 (F16_PH also its tile of 64).
        for p in (s, Problem("s8", 64, 4096, 4096, int8_scheme="per_group"),
                  Problem("s4", 8, 4096, 4096, group=128, scale_bytes=2), Problem("f32", 64, 4096, 4096),
                  Problem("f16", 64, 4096, 4096)):
            self.assertEqual(C.value_choices("nr", p, SCHEMA), [16, 32, 64, 128], p.dtype)
            narrow = [16, 32, 64] if SCHEMA.kind_of(p.dtype) == "f16_ph" else [16, 32]
            self.assertEqual(C.value_choices("nr", p, BF16_SLABS), narrow, p.dtype)
            sp = C.Space(p, SCHEMA, UARCH, ["nr"])
            self.assertLessEqual({64, 128}, {c.plan.nr for c in sp.iter_grid(1)}, p.dtype)
        self.assertEqual(C.value_choices("nr", Problem("bf16", 64, 4096, 4096, pack_nr=64), SCHEMA),
                         [16, 32, 64, 128])
        # Slabs of a wide tile lie inside pack blocks: none on 16-column blocks.
        self.assertEqual(C.value_choices("nr", Problem("bf16", 64, 4096, 4096, pack_nr=16), SCHEMA), [16])
        for key, values in (("bf16_alias", [0]), ("bf16_alias_mr", [4, 6, 12]), ("bf16_narrow_n", [0]),
                            ("bf16_narrow_n_min_m", [1]), ("bf16_traversal", [0])):
            self.assertEqual(C.value_choices(key, b, SCHEMA), values, key)
            self.assertIn(key, C.search_keys(SCHEMA, "bf16"))
            self.assertNotIn(key, C.search_keys(SCHEMA, "s8"))
            self.assertNotIn(key, C.search_keys(OLDER, "bf16"))
        sp = C.Space(b, SCHEMA, UARCH, ["nr", "bf16_alias", "bf16_alias_mr"])
        texts = [c.text for c in C.unique(sp.iter_grid(1), sp)]
        # bf16_alias_mr=12 keeps tall_rows: the plan of bf16_alias=0.
        self.assertEqual(texts, ["nr=16", "nr=64", "nr=128", "bf16_alias=0", "bf16_alias_mr=4", "bf16_alias_mr=6"])


if __name__ == "__main__":
    unittest.main()
