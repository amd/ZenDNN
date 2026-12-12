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
"""The heuristic port (DESIGN 4.4) and its rules, validation (11.2), resolution and plan identity."""

import contextlib
import dataclasses
import io
import os
import random
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_cases  # noqa: E402
from helpers import (ACCEL, ACCEL_INT8, ACCEL_ROW_BYTES, ACCEL_ROWS, BF16_SLABS, DESIGN,  # noqa: E402
                     DOMAINS8, EVERY_RULE, GRID, LARGE, MS, NEWER, NO_BLOCKS, OLDER, PASS, RULES_OFF, SCHEDULE,
                     SCHEMA, SHAPES, SMALL, UARCH, builtin, changed_fields, only, plan_of, rules_off)

from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning import problems as P  # noqa: E402
from native_brgemm_tuning import schema as S  # noqa: E402
from native_brgemm_tuning.backends import synthetic  # noqa: E402
from native_brgemm_tuning.candidates import parse_settings, value_choices  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402
from native_brgemm_tuning.schema import Schema, Uarch  # noqa: E402


class TestHeuristic(unittest.TestCase):
    def test_plans_without_the_rules(self):
        cases = [  # (problem, nr, mr, mb, threads, kc, col_groups) worked out from DESIGN 4.4
            (Problem("bf16", 1, 4096, 4096), 32, 12, 1, 32, 4096, 0),
            (Problem("bf16", 1, 256, 1536), 16, 6, 1, 16, 1536, 0),
            (Problem("bf16", 4096, 4096, 4096), 32, 12, 192, 32, 4096, 0),
            (Problem("bf16", 4096, 3840, 4096), 32, 12, 192, 32, 4096, 8),
            (Problem("bf16", 64, 4096, 14336), 32, 12, 64, 32, 8192, 0),
            (Problem("bf16", 64, 256, 4096), 16, 6, 36, 32, 4096, 0),
            (Problem("s8", 8, 6144, 4096), 32, 6, 8, 32, 4096, 0),
        ]
        for p, nr, mr, mb, threads, kc, cg in cases:
            q = rules_off(p)
            self.assertEqual((q.nr, q.mr, q.mb, q.threads, q.kc, q.col_groups), (nr, mr, mb, threads, kc, cg), p)
            self.assertIsNone(PL.validate_plan(q, p, SCHEMA), p)
            # A build without the rule keys plans so, its calls quantizing their source before the tile region
            # (a rule without a switch).
            self.assertEqual(PL.builtin_plan(p, UARCH, DESIGN), rules_off(p, int8_dq_fuse=0), p)

    def test_pins_and_parameters(self):
        p = Problem("bf16", 64, 4096, 14336)
        self.assertEqual(rules_off(p, kc_split="equal").kc, 7168)  # 14336 in two even passes
        self.assertEqual(rules_off(p, kc=1000).kc, 1000)
        self.assertEqual(rules_off(p, threads_cap=8).threads, 8)
        self.assertEqual(rules_off(Problem("bf16", 1, 256, 1536), min_tiles_per_thread=4).threads, 4)
        q = rules_off(Problem("bf16", 4096, 3840, 4096), schedule="slice")
        self.assertEqual(q.col_groups, 0)
        q = rules_off(Problem("bf16", 4096, 4096, 4096), schedule="row_groups")
        self.assertEqual(q.col_groups, 8)  # gcd(gcd(128, 32), the L3 domain 8)
        self.assertEqual(rules_off(Problem("bf16", 16, 4096, 4096), mb=100).mb, 16)  # clamped to M

    def test_l3_domain_from_the_topology(self):
        p = Problem("bf16", 4096, 4096, 4096)
        rows = PL.params_from_config({"schedule": "row_groups"}, SCHEMA)
        wide = UARCH.with_overrides("l3_domain_cores=32")
        self.assertEqual(PL.heuristic_plan(p, wide, rows, SCHEMA).col_groups, 32)  # gcd(gcd(128, 32), 32)
        self.assertEqual(PL.heuristic_plan(p, UARCH, rows, SCHEMA).col_groups, 8)
        pinned = PL.params_from_config({"schedule": "row_groups", "domain_threads": 8}, SCHEMA)
        self.assertEqual(PL.heuristic_plan(p, wide, pinned, SCHEMA).col_groups, 8)
        self.assertEqual(PL.heuristic_plan(p, UARCH.with_overrides("l3_domain_cores=8"), rows, SCHEMA),
                         PL.heuristic_plan(p, UARCH, rows, SCHEMA))

    def test_validation_rules(self):
        p = Problem("s8", 64, 4096, 4096)
        q = builtin(p)
        self.assertIsNone(PL.validate_plan(q, p, SCHEMA))
        broken = [dict(nr=256), dict(n_tiles=1), dict(mb=65), dict(mr=13), dict(threads=33),
                  dict(col_groups=33), dict(col_groups=4096), dict(row_unit=0), dict(int8_cw_mask=2),
                  dict(int8_rows_nv2=13), dict(int8_pass_quads=-1), dict(scratch_floats=1)]
        for change in broken:
            r = dataclasses.replace(q, **change)
            if "nr" in change:
                r = dataclasses.replace(r, n_tiles=p.n // change["nr"], scratch_floats=r.mb * change["nr"])
            self.assertIsNotNone(PL.validate_plan(r, p, SCHEMA), change)
        # Column groups of any count up to the team and the column tiles.
        self.assertIsNone(PL.validate_plan(dataclasses.replace(q, col_groups=3), p, SCHEMA))
        b = Problem("bf16", 64, 4096, 4096)
        qb = builtin(b)
        odd_kc = dataclasses.replace(qb, kc=1001, scratch_floats=qb.mb * qb.nr)
        self.assertIsNotNone(PL.validate_plan(odd_kc, b, SCHEMA))
        self.assertIsNotNone(PL.validate_plan(dataclasses.replace(qb, nr=16, n_tiles=256, mr=8,
                                                                  scratch_floats=8 * 16), b, SCHEMA))
        q16 = PL.resolve(p, {"nr": 16}, UARCH, SCHEMA).plan
        self.assertEqual(q16.nr, 16)
        self.assertIsNone(PL.validate_plan(dataclasses.replace(q16, int8_rows_nv2=13), p,
                                           SCHEMA))  # widths above nr are not checked

    def test_plans_are_of_their_family_engine(self):
        # validate_native_plan's engine rules: a plan runs its family's engine, a vec plan without
        # a grid of accumulators; the example machine offers no accel engine.
        for p in (Problem("bf16", 64, 4096, 4096), Problem("s8", 7, 512, 4096),
                  Problem("s4", 1, 512, 4096, group=128)):
            q = builtin(p)
            self.assertEqual((q.engine, q.tile_mt, q.tile_nt), ("vec", 0, 0))
            self.assertIsNone(PL.validate_plan(q, p, SCHEMA), p)
            grid = dataclasses.replace(q, tile_mt=1, tile_nt=1)
            self.assertIn("a vec plan has a grid", PL.validate_plan(grid, p, SCHEMA))
            accel = dataclasses.replace(grid, engine="accel")
            self.assertIn("not that of the family", PL.validate_plan(accel, p, SCHEMA))

    def accel_plan(self, p, mt, nt, schema=ACCEL, family="accel_bf16", **change):
        """The built-in plan of p on the accel family of schema's grid mt x nt."""
        q = dataclasses.replace(PL.builtin_plan(p, UARCH, schema), kind=family, engine="accel", tile_mt=mt,
                                tile_nt=nt, mr=ACCEL_ROWS * mt, nr=ACCEL_ROW_BYTES // 4 * nt, col_groups=0,
                                unit_tiles=0, gemv=False)
        q = dataclasses.replace(q, n_tiles=p.plan_n // q.nr, **change)
        return dataclasses.replace(q, scratch_floats=PL.scratch_floats(q, p))

    def test_accel_plans_take_the_rows_of_their_grid(self):
        # validate_native_plan's accel rule (native_accel_plan_misfit) on a schema whose tables hold an accel
        # family (helpers.ACCEL, synthetic): an accel plan is legal on a grid of its family's kernels with that
        # grid's rows and columns, past the vec kernels' 12 rows and what they cover (6 rows at nr 16), on a
        # route of its family that computes the problem's route, on the tiles only, over K passes of whole K
        # steps of its family.  Vec plans keep every rule and message, and every plan of a schema without an
        # accel family the 12-row bound.
        p = Problem("bf16", 64, 256, 4096)
        q = PL.builtin_plan(p, UARCH, ACCEL)
        self.assertEqual((q.kind, q.engine, ACCEL.route(p).family), ("bf16", "vec", "bf16"))
        self.assertIsNone(PL.validate_plan(q, p, ACCEL))
        self.assertEqual(PL.validate_plan(dataclasses.replace(q, mr=13), p, ACCEL), "mr=13 is outside 1 .. 12")
        tall = self.accel_plan(p, 3, 2)
        self.assertEqual((tall.mr, tall.nr), (15, 16))
        self.assertFalse(SCHEMA.covers("bf16", tall.mr, tall.nr))
        self.assertIsNone(PL.validate_plan(tall, p, ACCEL))
        self.assertIsNone(PL.validate_plan(self.accel_plan(p, 1, 4), p, ACCEL))
        self.assertEqual(PL.validate_plan(tall, p, SCHEMA), "mr=15 is outside 1 .. 12")
        for bad, why in [(self.accel_plan(p, 2, 2), "no accel kernel of accel_bf16 on the grid 2x2"),
                         (self.accel_plan(p, 3, 2, mr=10), "mr=10 or nr=16 is not that of the grid 3x2"),
                         (self.accel_plan(p, 3, 2, gemv=True), "an accel plan is a plan of the tiles"),
                         (self.accel_plan(p, 3, 2, kc=1001), "kc=1001 is below K and not a whole number"),
                         (self.accel_plan(p, 3, 2, kind="bf16"), "engine=accel is not that of the family")]:
            self.assertIn(why, PL.validate_plan(bad, p, ACCEL) or "")
        f32 = Problem("f32", 64, 256, 4096)
        self.assertIn("no route of accel_bf16 computes the problem's route",
                      PL.validate_plan(self.accel_plan(f32, 3, 2), f32, ACCEL) or "")

    def test_an_accel_plan_takes_the_kernels_of_its_route(self):
        # The routes of an accel family register their grids apart (helpers.ACCEL_INT8, synthetic: per-channel
        # kernels on 3 x 2 only, per-group kernels on 1 x 4 only): a plan is legal only on a grid of the kernels
        # of its route, the route of its family that computes the problem's, whatever the family's other route
        # has there.
        for scheme, mine, other in (("per_channel", (3, 2), (1, 4)), ("per_group", (1, 4), (3, 2))):
            p = Problem("s8", 64, 256, 4096, int8_scheme=scheme)
            q = self.accel_plan(p, *mine, schema=ACCEL_INT8, family="accel_int8")
            self.assertIsNone(PL.validate_plan(q, p, ACCEL_INT8), scheme)
            q = self.accel_plan(p, *other, schema=ACCEL_INT8, family="accel_int8")
            self.assertEqual(PL.validate_plan(q, p, ACCEL_INT8),
                             "no accel kernel of accel_int8 on the grid %dx%d for %s" % (other + (scheme,)))

    def test_an_accel_plan_pairs_at_the_width_of_its_grid(self):
        # A gated call pairs its halves at native_paired_width's width, which widens tiles of 16 or 32
        # columns; an accel plan keeps its grid's columns: it pairs where that width is its own, else stages.
        p = Problem("bf16", 64, 4096, 4096, epilogue="gated")
        vec16 = dataclasses.replace(PL.builtin_plan(p, UARCH, ACCEL), nr=16)
        wide = PL.paired_width(vec16, p)
        self.assertIn(wide, (32, 64))
        self.assertEqual(PL.paired_width(self.accel_plan(p, 3, 2), p), 0)
        for nt in (4, 8, 16):
            q = self.accel_plan(p, 1, nt)
            vec = dataclasses.replace(q, engine="vec", kind="bf16", tile_mt=0, tile_nt=0)
            self.assertEqual(PL.paired_width(q, p), q.nr if PL.paired_width(vec, p) == q.nr else 0, nt)
        self.assertEqual(PL.log_pairing(self.accel_plan(p, 3, 2), p), "staged")

    def test_resolve_drops_an_illegal_override(self):
        p = Problem("bf16", 8, 4096, 4096)
        r = PL.resolve(p, {"nr": 16, "tile_rows": 8}, UARCH, SCHEMA)
        self.assertFalse(r.applied)
        self.assertIn("kernel", r.reason)
        self.assertEqual(r.plan, builtin(p))
        r = PL.resolve(p, {"nr": 16}, UARCH, SCHEMA)
        self.assertTrue(r.applied)
        self.assertEqual(r.plan.nr, 16)

    def test_pinned_bf16_rows_stop_the_narrowing(self):
        p = Problem("bf16", 1, 256, 4096)  # 8 tiles of 32 for 32 threads: narrows to 16
        self.assertEqual(rules_off(p).nr, 16)
        self.assertEqual(rules_off(p, mr=8).nr, 32)  # no 8-row kernel at 16 columns
        self.assertEqual(rules_off(p, mr=6).nr, 16)
        self.assertEqual(rules_off(Problem("s8", 1, 256, 4096), mr=8).nr, 16)


class TestRules(unittest.TestCase):
    """The rules of the built-in plan, as the library's rule tests state them."""

    def test_rule_switches(self):
        def rules(text, schema=SCHEMA):
            return tuple(PL.rule_switches(PL.params_from_config(parse_settings(text, schema), schema)))

        # The core's rules: makespan, l1_pass, traffic_groups, bf16_alias and blocks (a family reads its own).
        self.assertEqual(PL.rule_switches(PL.BUILTIN_PARAMS), (True,) * 5)
        self.assertEqual(rules(""), (True,) * 5)
        self.assertEqual(rules(RULES_OFF), (False,) * 5)
        self.assertEqual(rules("l1_pass=0"), (True, False, True, True, True))
        self.assertEqual(rules(only("traffic_groups")), (False, False, True, False, False))
        self.assertEqual(rules("bf16_narrow_n=0,blocks=0"), (True, True, True, True, False))
        self.assertEqual(rules("bf16_superblock=0"), (True,) * 5)
        # A pinned traversal leaves the switches as they are.
        self.assertEqual(rules("traversal=m_inner"), (True,) * 5)
        # The switches, the cost model's included, default to 1; a rule whose switch the schema lacks is
        # one its build does not have.
        self.assertEqual([SCHEMA.key(s).default for s in PL.RULE_SWITCHES], [1] * len(PL.RULE_SWITCHES))
        for s in (SCHEMA, OLDER, NO_BLOCKS, DESIGN):
            self.assertEqual([PL.builtin_params(s)[name] != 0 for name in PL.RULE_SWITCHES],
                             [name in s.key_map for name in PL.RULE_SWITCHES], s.source)

    def test_builtin_plan_of_each_schema(self):
        for p in (Problem("bf16", 32, 4096, 4096), Problem("s8", 32, 4096, 4096), Problem("bf16", 128, 1536, 4096),
                  Problem("bf16", 4096, 28672, 4096), Problem("bf16", 4096, 4096, 14336)):
            on, off = plan_of("", p), plan_of(RULES_OFF, p)
            self.assertNotEqual(on, off, p)
            self.assertEqual((PL.builtin_plan(p, SMALL, SCHEMA), plan_of(EVERY_RULE, p)), (on, on), p)
            self.assertEqual(PL.resolve(p, {}, SMALL, SCHEMA).plan, on, p)
            self.assertEqual(PL.builtin_plan(p, SMALL, DESIGN), plan_of(RULES_OFF + ",int8_dq_fuse=0", p), p)

    def test_gain_bound_and_slice_makespan(self):
        self.assertEqual([PL.gain_bound(w, g) for w, g in ((1000, 5), (101, 5), (7, 0), (7, 100), (7, -3))],
                         [950, 96, 7, 0, 7])
        rng = random.Random(3)
        for _ in range(3000):
            nr, mb, n_tiles = rng.choice([16, 32]), rng.randint(1, 40), rng.randint(1, 12)
            M = rng.randint(1, 8 * mb)
            m = PL.ceil_div(M, mb)
            g = PL.Grid(nr, 6, mb, m, n_tiles)
            workers, by_bytes = rng.randint(1, 40), rng.random() < 0.5
            # The busiest slice of each order, tile by tile (m_inner: the row blocks of each column tile;
            # n_inner: the column tiles of each row block); the longer slices spread as the library does.
            for order, in_last in (("m_inner", lambda t: t % m == m - 1), ("n_inner", lambda t: t // n_tiles == m - 1)):
                busiest, t0, err = 0, 0, 0
                per, extra = divmod(m * n_tiles, workers)
                for _w in range(workers):
                    err += extra
                    size = per + (err >= workers)
                    err -= workers if err >= workers else 0
                    work = sum(PL.tile_work(nr, M - (m - 1) * mb if in_last(t) else mb, by_bytes)
                               for t in range(t0, t0 + size))
                    busiest, t0 = max(busiest, work), t0 + size
                case = (g, M, workers, by_bytes, order)
                self.assertEqual(PL.slice_makespan(g, M, workers, by_bytes, PL.INT64_MAX, order), busiest, case)
                bound = rng.randint(1, busiest + 2)
                got = PL.slice_makespan(g, M, workers, by_bytes, bound, order)
                self.assertEqual(got < bound, busiest < bound, case)
                if busiest < bound:
                    self.assertEqual(got, busiest, case)
        # As NativeCostModel.SliceMakespanFollowsTheOrder states it.
        g = PL.Grid(32, 12, 132, 32, 4)
        self.assertEqual([PL.slice_makespan(g, 4096, w, 0, b, o) for w, b, o in (
            (126, PL.INT64_MAX, "m_inner"), (126, PL.INT64_MAX, "n_inner"), (126, 5000, "n_inner"),
            (128, PL.INT64_MAX, "n_inner"))], [132 * 32 + 4 * 32, 2 * 132 * 32, 5000, 132 * 32])

    def test_idle_row_groups_of_any_team(self):
        # As NativeCostModel.IdleRowGroupsOfAnyTeam states it.
        q = PL.Plan()
        q.nr, q.mr, q.mb, q.m_blocks, q.n_tiles, q.threads, q.row_unit = 32, 12, 48, 4, 6, 5, 12
        self.assertEqual([PL.idle_col_groups(q, 192, 8, 0, PL.INT64_MAX, a) for a in (True, False)], [3, 1])
        self.assertLess(PL.row_group_work(q, 3, 16, 192, 0), PL.row_group_work(q, 1, 16, 192, 0))

    def test_worked_examples(self):
        def plan(text, m, n, k, dtype="bf16", uarch=SMALL):
            return plan_of(text, Problem(dtype, m, n, k), uarch)

        # L1 pass: eight equal passes over K=4096 for M=32; INT8, whose weight fits the L2 of the threads, five
        # passes of 205 quads at 75 percent of L1, four of 256 at the pinned 100.
        self.assertEqual(plan(RULES_OFF, 32, 4096, 4096).kc, 4096)
        self.assertEqual(plan("", 32, 4096, 4096).kc, 512)
        self.assertEqual(plan("l1_pass=0", 32, 4096, 4096).kc, 4096)
        self.assertEqual(plan("", 32, 4096, 4096).scratch_floats, 32 * 32)
        self.assertEqual(plan(RULES_OFF, 32, 4096, 4096, "s8").int8_pass_quads, 0)
        self.assertEqual(plan("", 32, 4096, 4096, "s8").int8_pass_quads, 205)
        self.assertEqual(plan("l1_pct=100", 32, 4096, 4096, "s8").int8_pass_quads, 256)
        # One call's rows per tile: no pass.
        self.assertEqual(plan("", 8, 4096, 4096).kc, 4096)
        self.assertEqual(plan("", 8, 4096, 4096, "s8").int8_pass_quads, 0)
        # Makespan: never narrower than the width of the narrowing.
        self.assertEqual(plan("", 1, 1536, 4096).nr, 32)
        self.assertEqual(plan("", 1, 1536, 4096, "s8").nr, 32)
        self.assertEqual(plan("", 1, 1536, 4096).mb, 1)
        self.assertEqual(plan(RULES_OFF, 128, 1536, 4096).mb, 128)
        self.assertEqual(plan("", 128, 1536, 4096).mb, 72)
        off, on = plan(RULES_OFF, 128, 256, 1536), plan("", 128, 256, 1536)
        self.assertEqual((off.nr, off.mb), (16, 66))
        self.assertEqual((on.nr, on.mr, on.mb, on.tiles), (32, 12, 36, 32))
        self.assertEqual(plan(RULES_OFF, 1031, 96, 5120).tiles, 33)
        n96 = plan("", 1031, 96, 5120)
        self.assertEqual((n96.mb, n96.tiles, n96.threads), (108, 30, 30))
        self.assertEqual(plan("", 1031, 256, 1536).mb, 132)
        # Traffic: row groups in each 8-core domain when the source overflows its L3.
        self.assertEqual(plan(RULES_OFF, 4096, 28672, 4096).col_groups, 0)
        self.assertEqual(plan("", 4096, 28672, 4096).col_groups, 8)
        self.assertEqual(plan("", 3077, 28672, 4096).col_groups, 0)
        self.assertEqual(plan("", 4096, 28672, 4096, uarch=LARGE).col_groups, 0)
        self.assertEqual(plan("traffic_groups=0", 4096, 28672, 4096).col_groups, 0)

    def test_single_row_block_passes(self):
        """A single row block of more than l1_pass_max_mb rows, up to decode_m, takes K passes by the
        weight's fit (NativeTuningRules.SingleRowBlockPasses): within three quarters of an L3 domain the L1
        pass, within the team's L3 a quarter of L2 for the block's source rows, above it a slab of an eighth
        of L2; several row blocks, more rows than decode_m and l1_pass=0 keep all of K."""
        def plan(text, m, n, k, dtype="bf16"):
            return plan_of(text, Problem(dtype, m, n, k), SMALL)

        self.assertEqual(plan("", 128, 2880, 4096).kc, 512)
        self.assertEqual(plan("", 128, 4096, 4096).kc, 1024)
        self.assertEqual(plan("", 128, 5120, 32768).kc, 2048)
        self.assertEqual(plan("", 128, 16384, 5120).kc, 1708)
        self.assertEqual(plan("", 96, 4096, 4096).kc, 1024)
        self.assertEqual(plan("", 128, 4096, 4096, "s8").int8_pass_quads, 256)
        self.assertEqual(plan("", 128, 10240, 4096, "s8").int8_pass_quads, 512)
        self.assertEqual(plan("", 128, 5120, 32768, "s8").int8_pass_quads, 1024)
        two = plan("", 128, 1536, 6144)
        self.assertEqual((two.m_blocks, two.kc), (2, 6144))
        self.assertEqual(plan("", 160, 4096, 4096).kc, 4096)
        self.assertEqual(plan("", 160, 4096, 4096, "s8").int8_pass_quads, 0)
        self.assertEqual(plan("l1_pass=0", 128, 4096, 4096).kc, 4096)
        self.assertEqual(plan("l1_pass_max_mb=128", 128, 4096, 4096).kc, 512)
        self.assertEqual(PL.fit_pass_k(Problem("bf16", 128, 4096, 4096), SMALL, 32, 8, 128, 2, 32), 1024)
        self.assertEqual(PL.fit_pass_k(Problem("bf16", 128, 2880, 4096), SMALL, 32, 8, 128, 2, 32), 0)
        # Two thirds of SMALL's L1d hold fewer than 192 words of the tile's pass, of bf16 and of s8: all of K; a
        # weight past three quarters of a domain keeps its passes.
        l1_small = SMALL.with_overrides(f"l1d_bytes={SMALL.l1d_bytes * 2 // 3}")
        self.assertEqual(plan_of("", Problem("bf16", 128, 2880, 4096), l1_small).kc, 4096)
        self.assertEqual(plan_of("", Problem("s8", 128, 4096, 4096), l1_small).int8_pass_quads, 0)
        self.assertEqual(plan_of("", Problem("bf16", 128, 4096, 4096), l1_small).kc, 1024)
        # So does a K whose equal passes come below 192 words (s8 K 1152: two of 144 quads; bf16 K 576: two of 144
        # words); equal passes of 192 words stay.
        self.assertEqual(plan("", 128, 4096, 1152, "s8").int8_pass_quads, 0)
        self.assertEqual(plan("", 128, 4096, 1536, "s8").int8_pass_quads, 192)
        self.assertEqual(plan("", 128, 4096, 576).kc, 576)
        self.assertEqual(plan("", 128, 4096, 768).kc, 384)
        # An INT8 tile takes these passes only where an L3 domain holds at most 16 cores; its decode block keeps
        # its pass, and BF16 takes the L1 pass.
        self.assertEqual(plan_of("", Problem("s8", 128, 4096, 4096), LARGE).int8_pass_quads, 0)
        self.assertEqual(plan_of("", Problem("s8", 96, 2560, 1536), LARGE).int8_pass_quads, 0)
        self.assertEqual(plan_of("", Problem("s8", 64, 4096, 4096), LARGE).int8_pass_quads, 205)
        self.assertEqual(plan_of("", Problem("bf16", 128, 4096, 4096), LARGE).kc, 586)

    def test_decode_pass_shares(self):
        """At l1_pct -1 a decode block takes the L1 pass's share by the weight against the L2 of the plan's
        threads, one a physical core (NativeTuningRules.DecodePassShares): 75 percent where an s8 weight fits
        it or the column tiles of the busiest L2 of a bf16 one an eighth of it and the slab over all of K
        exceeds L1, 150 percent where a bf16 one does not fit it in a block of more than four calls where an
        L3 domain holds at most 16 cores; 100 otherwise, and for f16 and f32 weights (one K value a word)."""
        def plan(text, m, n, k, dtype="bf16", uarch=SMALL):
            return plan_of(text, Problem(dtype, m, n, k), uarch)

        self.assertEqual(PL.builtin_params(SCHEMA)["l1_pct"], -1)
        self.assertEqual(plan("", 32, 1024, 1536).kc, 384)
        self.assertEqual(plan("", 32, 4096, 4096).kc, 512)
        self.assertEqual(plan("", 32, 2560, 1536).kc, 512)
        self.assertEqual(plan("", 32, 1280, 1536).kc, 512)
        self.assertEqual(plan("l1_pct=75", 32, 1280, 1536).kc, 384)
        # SMT siblings share their core's L2: 32 threads of 16 physical cores weigh the weight against 16 L2s.
        smt = SMALL.with_overrides("physical_cores=16")
        self.assertEqual(plan("", 64, 4096, 4096, uarch=smt).kc, 820)
        self.assertEqual(plan("", 32, 6144, 4096, "s8", uarch=smt).int8_pass_quads, 256)
        smt = SMALL.with_overrides("physical_cores=32")
        self.assertEqual(plan("", 64, 4096, 4096, uarch=smt).kc, 512)
        self.assertEqual(plan("", 32, 6144, 4096, "s8", uarch=smt).int8_pass_quads, 205)
        self.assertEqual(plan("", 64, 4096, 4096).kc, 512)
        self.assertEqual(plan("", 64, 6144, 4096, uarch=LARGE).kc, plan("l1_pct=100", 64, 6144, 4096, uarch=LARGE).kc)
        self.assertNotEqual(plan("l1_pct=150", 64, 6144, 4096, uarch=LARGE).kc,
                            plan("l1_pct=100", 64, 6144, 4096, uarch=LARGE).kc)
        self.assertEqual(plan("", 32, 6144, 4096).kc, 512)
        self.assertEqual(plan("", 64, 6144, 4096).kc, 820)
        self.assertEqual(plan("", 64, 28672, 4096).kc, 820)
        self.assertEqual(plan("", 48, 28672, 4096).kc, 512)
        self.assertEqual(plan("", 32, 4096, 4096, "s8").int8_pass_quads, 205)
        self.assertEqual(plan("", 32, 10240, 4096, "s8").int8_pass_quads, 256)
        self.assertEqual(plan("", 32, 1024, 1024, "s8").int8_pass_quads, 0)
        self.assertEqual(plan("", 24, 1024, 1536).kc, 512)
        self.assertEqual(plan("l1_pct=100", 32, 1024, 1536).kc, 512)
        self.assertEqual(plan("l1_pct=100", 32, 4096, 4096, "s8").int8_pass_quads, 256)
        for dtype in ("f16", "f32"):
            for m, n, k in ((32, 1024, 1536), (64, 1024, 1536), (32, 6144, 4096), (64, 6144, 4096)):
                self.assertEqual(plan("", m, n, k, dtype).kc, plan("l1_pct=100", m, n, k, dtype).kc, (dtype, m, n, k))

    def test_domain_bounds_read_the_machine_cores(self):
        """The rules bounded by an L3 domain of at most 16 cores (the decode block's 150 percent share, an INT8
        single row block's K passes by the weight's fit, the INT8 blocks schedule from 2048 rows) read the cores
        of the machine's L3 domain, whatever domain_threads sets; domain_threads deals the work
        (NativeTuningRules.DomainBoundsReadTheMachineCores)."""
        def plan(text, m, n, k, dtype, uarch, threads=32):
            return plan_of(text, Problem(dtype, m, n, k, threads=threads), uarch)

        for dt in (8, 16):
            pin = f"domain_threads={dt}"
            self.assertEqual(plan(pin, 64, 6144, 4096, "bf16", LARGE).kc,
                             plan(pin + ",l1_pct=100", 64, 6144, 4096, "bf16", LARGE).kc, pin)
            self.assertEqual(plan(pin, 128, 4096, 4096, "s8", LARGE).int8_pass_quads, 0, pin)
            self.assertEqual(plan(pin, 96, 2560, 1536, "s8", LARGE).int8_pass_quads, 0, pin)
            self.assertEqual(plan(pin, 2048, 4096, 4096, "s8", LARGE, threads=64).unit_tiles, 0, pin)
            q = plan(pin, 3072, 4096, 4096, "s8", LARGE, threads=64)
            self.assertEqual((q.unit_tiles, q.domain_threads), (1, dt), pin)
        wide = "domain_threads=32"
        self.assertEqual(plan(wide, 64, 6144, 4096, "bf16", SMALL).kc,
                         plan(wide + ",l1_pct=150", 64, 6144, 4096, "bf16", SMALL).kc)
        self.assertEqual(plan(wide, 128, 4096, 4096, "s8", SMALL).int8_pass_quads, 256)
        q = plan(wide, 2048, 4096, 4096, "s8", SMALL, threads=64)
        self.assertEqual((q.unit_tiles, q.domain_threads), (1, 32))

    def test_a_team_on_shared_cores_takes_their_domain(self):
        """A team of more threads than the physical cores it runs on plans as a domain_threads pin of the cores of
        an L3 domain times its threads a core, rounded up, its memory terms on the cores of a domain
        (shared_cores); a team that fits the cores keeps the plan of unknown cores, and a domain_threads pin stays
        (NativeTuningPlanDomain.TeamOnSharedCoresTakesTheirDomain)."""
        cores = SMALL.with_overrides("physical_cores=24")
        self.assertEqual([PL.team_domain_threads(t, cores) for t in (1, 24, 25, 30, 37, 48, 61, 96)],
                         [0, 0, 9, 10, 13, 16, 21, 32])
        self.assertEqual(PL.team_domain_threads(48, SMALL), 0)
        hp = PL.params_from_config({}, SCHEMA)
        for threads in (8, 24, 25, 37, 48, 61, 96):
            dt = PL.team_domain_threads(threads, cores)
            for n, k in SHAPES:
                for m in MS:
                    for dtype in ("bf16", "s8"):
                        p = Problem(dtype, m, n, k, threads=threads)
                        want = (PL.heuristic_plan(p, cores, dict(hp, domain_threads=dt, shared_cores=True), SCHEMA)
                                if dt else plan_of("", p, SMALL))
                        self.assertEqual(plan_of("", p, cores), want, p)
                        q = plan_of("schedule=blocks,domain_threads=8", p, cores)
                        self.assertEqual(q.domain_threads, 8, p)

    def test_domain_threads_on_shared_cores_keep_the_link(self):
        """A domain_threads setting on a team of more threads than its cores keeps its domains and the memory terms
        the cores of a domain: 64 threads on 32 cores of 8-core domains plan with domain_threads 16 as without it,
        not as the setting on cores the plan does not know
        (NativeTuningPlanDomain.DomainThreadsOnSharedCoresKeepTheLink)."""
        cores = DOMAINS8.with_overrides("physical_cores=32")
        self.assertEqual(PL.team_domain_threads(64, cores), 16)
        linked = 0
        for n, k in SHAPES:
            for m in MS:
                for dtype in ("bf16", "s8"):
                    p = Problem(dtype, m, n, k, threads=64)
                    automatic = plan_of("", p, cores)
                    self.assertEqual(plan_of("domain_threads=16", p, cores), automatic, p)
                    linked += plan_of("domain_threads=16", p, DOMAINS8) != automatic
        self.assertGreater(linked, 0)

    def test_a_team_takes_its_topology(self):
        """As native_team_uarch: a campaign's machine whose dump read its CPU set gives each team the cores of its
        first places (else the set's) and the set's domain, and a team the set does not hold the machine's: 32
        places of one core each, its two CPUs, on 8-core domains, dumped at 16 threads (16 cores), give a team of 64
        all 32 cores and domains of 16 threads; a machine of no set read keeps its own."""
        by_core = tuple(range(1, 33))
        machine = dict(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=8, l3_domain_cores=8)
        u = Uarch(physical_cores=16, cpuset_cpus=64, place_cores=by_core, cpuset_cores=32, set_domain=8,
                  machine_cores=128, machine_domain=8, **machine)
        self.assertEqual([PL.team_uarch(u, t).physical_cores for t in (16, 64, 65)], [16, 32, 128])
        self.assertEqual(PL.team_domain_threads(64, PL.team_uarch(u, 64)), 16)
        self.assertIs(PL.team_uarch(SMALL, 64), SMALL)
        p = Problem("bf16", 256, 4096, 4096, threads=64)
        self.assertEqual(plan_of("", p, u), plan_of("", p, Uarch(physical_cores=32, **machine)))
        # A topology pinned through --uarch holds for every team; a pinned domain alone leaves the cores to the team.
        teams = (16, 64, 65)
        pinned = u.with_overrides("physical_cores=12,l3_domain_cores=4")
        self.assertEqual([(PL.team_uarch(pinned, t).physical_cores, PL.team_uarch(pinned, t).l3_domain_cores)
                          for t in teams], [(12, 4)] * 3)
        self.assertEqual(PL.team_place_cores(pinned, 32), ())
        domain = u.with_overrides("l3_domain_cores=4")
        self.assertEqual([(PL.team_uarch(domain, t).physical_cores, PL.team_uarch(domain, t).l3_domain_cores)
                          for t in teams], [(16, 4), (32, 4), (128, 4)])
        bare = Uarch(**dict(machine, physical_cores=12, l3_domain_cores=4))
        self.assertEqual(plan_of("", p, pinned), plan_of("", p, bare))
        # The library dumps the cores of regular places only (no two share a CPU or a physical core, each holds the
        # same number of cores): nine places of 2 cores give a team of 6 the cores of its first places and a team
        # of 18 all of them; places of 1, 1 and 16 cores, or a place of 16 cores and places of one of its CPUs each,
        # give none, and 6 threads take the cores of the set.  So does a table no regular places give, where a
        # place adds fewer cores than the first: places of 2 cores, the two CPUs of each core in two of them (2, 2,
        # 4, 4), or places of one CPU, the two of a core next to each other (1, 1, 2, 2, ...).
        common = dict(physical_cores=18, cpuset_cpus=18, cpuset_cores=18, set_domain=8, machine_cores=128,
                      machine_domain=8, **machine)
        regular = Uarch(place_cores=tuple(range(2, 19, 2)), **common)
        self.assertEqual([PL.team_uarch(regular, t).physical_cores for t in (6, 18)], [12, 18])
        self.assertEqual(PL.team_place_cores(regular, 6), tuple(range(2, 19, 2)))
        self.assertEqual(PL.team_uarch(Uarch(**common), 6).physical_cores, 18)
        self.assertEqual(PL.team_domain_threads(6, PL.team_uarch(Uarch(**common), 6)), 0)
        for shared in ((2, 2, 4, 4), tuple((n + 1) // 2 for n in range(1, 19))):
            crossed = Uarch(place_cores=shared, **common)
            self.assertEqual((PL.team_uarch(crossed, 4).physical_cores, PL.team_place_cores(crossed, 4)), (18, ()),
                             shared)

    def test_workers_use_the_l2_caches_of_their_cores(self):
        """The L2 caches a plan counts are those of its workers' cores, the first threads of the team, which on
        shared cores take them in order (NativeTuningPlanDomain.WorkersUseTheL2CachesOfTheirCores)."""
        mach = PL.Machine(False, 24)
        for workers, team, caches in ((8, 48, 4), (8, 24, 8), (8, 8, 8), (48, 48, 24), (7, 36, 5), (1, 48, 1)):
            self.assertEqual(PL.plan_l2_caches(PL.Plan(threads=workers), mach, team, {}), caches, (workers, team))
        self.assertEqual(PL.plan_l2_caches(PL.Plan(threads=8), PL.Machine(False, 0), 48, {}), 8)
        u = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=8, l3_domain_cores=6,
                  physical_cores=24)
        p = Problem("s8", 32, 1536, 4096, threads=48)
        capped = plan_of("threads_cap=8", p, u)
        shared = plan_of("threads_cap=8,l1_pct=100", p, u)
        self.assertEqual(capped.threads, 8)
        self.assertNotEqual(shared.int8_pass_quads, plan_of("threads_cap=8,l1_pct=75", p, u).int8_pass_quads)
        self.assertEqual((capped.int8_pass_quads, capped.domain_threads),
                         (shared.int8_pass_quads, shared.domain_threads))
        # The cores of the team's places where the machine's schema dump gives them and its CPU set holds the team,
        # as the library's process planner gives them: a team of 16 on 12 places of one core, the first 4 of both
        # its CPUs, binds two threads to each of those 4, so 8 workers use 4 caches, not the team's proportion of 6.
        table = tuple(range(1, 13))
        mach = PL.Machine(False, 12)
        self.assertEqual(PL.plan_l2_caches(PL.Plan(threads=8), mach, 16, {}), 6)
        self.assertEqual(PL.plan_l2_caches(PL.Plan(threads=8), mach, 16, {"place_cores": table}), 4)
        placed = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=8, l3_domain_cores=6,
                       physical_cores=12, cpuset_cpus=16, place_cores=table)
        self.assertEqual((PL.team_place_cores(placed, 16), PL.team_place_cores(placed, 17)), (table, ()))
        self.assertEqual(PL.team_place_cores(placed.with_overrides("l2_bytes=1048576"), 16), table)
        p16 = Problem("s8", 32, 1536, 4096, threads=16)
        on_places = plan_of("threads_cap=8", p16, placed)
        self.assertEqual(on_places.threads, 8)
        self.assertEqual(on_places.int8_pass_quads, plan_of("threads_cap=8,l1_pct=100", p16, placed).int8_pass_quads)
        unplaced = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=8,
                         l3_domain_cores=6, physical_cores=12)
        self.assertEqual(plan_of("threads_cap=8", p16, unplaced).int8_pass_quads,
                         plan_of("threads_cap=8,l1_pct=75", p16, unplaced).int8_pass_quads)

    def test_single_row_block_passes_of_an_older_build(self):
        """A schema whose l1_pct has no auto value is a build without the K passes of a single row block of more
        than l1_pass_max_mb rows, which no key of its own switches: for it the tuner plans such a block over all
        of K, as that build does, and a block of up to l1_pass_max_mb rows takes the L1 pass of its l1_pct."""
        keys = [dict({n: v for n, v in k.items() if n != "auto"}, default=100, min=1) if k["name"] == "l1_pct"
                else k for k in SCHEMA.doc["keys"]]
        older = Schema(dict(SCHEMA.doc, keys=keys), SCHEMA.source + " with l1_pct 100 and no auto value")
        self.assertTrue(PL.single_block_passes(SCHEMA))
        self.assertFalse(PL.single_block_passes(older))

        def plan(text, m, n, k, dtype, schema):
            return plan_of(text, Problem(dtype, m, n, k), SMALL, schema)

        for m in (96, 128):
            self.assertEqual(plan("", m, 4096, 4096, "bf16", older).kc, 4096, m)
            self.assertEqual(plan("", m, 4096, 4096, "s8", older).int8_pass_quads, 0, m)
            self.assertEqual(plan("", m, 4096, 4096, "bf16", SCHEMA).kc, 1024, m)
            self.assertEqual(plan("", m, 4096, 4096, "s8", SCHEMA).int8_pass_quads, 256, m)
        for dtype in ("bf16", "s8"):
            for m, n, k in ((32, 4096, 4096), (64, 6144, 4096)):
                self.assertEqual(plan("", m, n, k, dtype, older), plan("l1_pct=100", m, n, k, dtype, SCHEMA),
                                 (dtype, m, n, k))

    def test_resolution_log_and_signature_of_a_rule_plan(self):
        p = Problem("s8", 32, 4096, 4096)
        q = PL.builtin_plan(p, SMALL, SCHEMA)
        self.assertEqual(PL.plan_log_fields(q, p)["int8_pass"], "205")
        self.assertIn(("quads", 205), PL.effective_signature(q, p))
        r = PL.resolve(p, parse_settings(RULES_OFF, SCHEMA), SMALL, SCHEMA)
        self.assertTrue(r.applied)
        self.assertEqual(PL.plan_log_fields(r.plan, p)["int8_pass"], "rule")
        self.assertNotEqual(PL.effective_signature(r.plan, p), PL.effective_signature(q, p))

    def test_each_rule_changes_only_its_fields(self):
        rules = ((only("makespan"), set(GRID + PASS + ("col_groups", "scratch_floats"))),
                 (only("l1_pass"), set(PASS + ("scratch_floats",))),
                 (only("traffic_groups"), {"col_groups"}))
        changed = {r: 0 for r, _ in rules}
        for uarch in (SMALL, LARGE):
            for threads in (8, 32, 64):
                for n, k in SHAPES:
                    for m in MS:
                        for dtype in ("bf16", "s8"):
                            p = Problem(dtype, m, n, k, threads=threads)
                            base = plan_of(RULES_OFF, p, uarch)
                            for text, fields in rules:
                                diff = changed_fields(plan_of(text, p, uarch), base)
                                self.assertLessEqual(diff, fields, (text, p))
                                changed[text] += bool(diff)
                            self.assertEqual(plan_of("", p, uarch), plan_of(EVERY_RULE, p, uarch), p)
        self.assertTrue(all(changed.values()), changed)

    def test_legal_for_domains_and_teams(self):
        hp, blocks = PL.builtin_params(SCHEMA), 0
        for domain in (1, 3, 8, 64):
            for l3 in (8, 128):
                uarch = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=l3 << 20, family_l3_cores=1,
                              l3_domain_cores=domain)
                for threads in (1, 7, 32, 33, 64, 256):
                    for n, k in SHAPES:
                        for m in MS:
                            for dtype in ("bf16", "s8"):
                                p = Problem(dtype, m, n, k, threads=threads)
                                q = PL.heuristic_plan(p, uarch, hp, SCHEMA)
                                self.assertIsNone(PL.validate_plan(q, p, SCHEMA), (domain, l3, p))
                                blocks += q.unit_tiles > 0
        self.assertGreater(blocks, 0)

    def test_keys_the_mirror_does_not_read(self):
        # A key of a newer build: in the schema, but no mirrored plan reads it.
        p = Problem("bf16", 32, 4096, 4096)
        self.assertFalse(PL.mirrored("newer_pct"))
        self.assertEqual(PL.builtin_params(NEWER)["newer_pct"], 50)
        self.assertEqual(PL.builtin_plan(p, SMALL, NEWER), PL.builtin_plan(p, SMALL, SCHEMA))
        r = PL.resolve(p, {"newer_pct": 10, "nr": 16}, SMALL, NEWER)
        self.assertEqual((r.applied, r.reason), (False, "newer_pct: not mirrored"))
        self.assertEqual(r.plan, PL.builtin_plan(p, SMALL, NEWER))


class TestSlabTiles(unittest.TestCase):
    """Tiles of several slabs of every type."""

    def test_wide_tiles_of_every_type(self):
        # Every type takes tiles of 64 and 128 columns of slabs of its widest call (32 columns, the
        # F16_PH tile of 64), with the rows of the slab; only a pin reaches them, and a build whose
        # registry has them for BF16 only rejects them.
        f16_kind = SCHEMA.kind_of("f16")
        cases = [(Problem("s8", 64, 4096, 4096), "int8"),
                 (Problem("s8", 64, 4096, 4096, int8_scheme="per_group"), "int8"),
                 (Problem("s4", 64, 4096, 4096, group=128, scale_bytes=2), "int4"),
                 (Problem("s4", 64, 4096, 4096, group=4096, scale_bytes=2), "int4"),
                 (Problem("f32", 64, 4096, 4096), "f32"), (Problem("f16", 64, 4096, 4096), f16_kind)]
        for p, kind in cases:
            self.assertTrue(PL.slab_tile_width(kind, 128, 32), kind)
            self.assertEqual(PL.slab_tile_width(kind, 64, 32), kind != "f16_ph", kind)
            for nr in (64, 128):
                r = PL.resolve(p, {"nr": nr}, SMALL, SCHEMA)
                self.assertTrue(r.applied, (p, nr, r.reason))
                self.assertEqual((r.plan.nr, r.plan.kind, r.plan.n_tiles), (nr, kind, 4096 // nr))
                self.assertEqual(r.plan.scratch_floats, PL.scratch_floats(r.plan, p))
                self.assertEqual(PL.resolve(p, {"nr": nr}, SMALL, BF16_SLABS).applied, kind == "f16_ph" and nr == 64)
            self.assertLessEqual(builtin(p).nr, 64 if kind == "f16_ph" else 32, p)
        for kind in ("bf16", "int8", "f16_ph"):
            self.assertFalse(PL.slab_tile_width(kind, 96, 32))
            self.assertFalse(PL.slab_tile_width(kind, 256, 32))


class TestBlocks(unittest.TestCase):
    """The blocks schedule and its rule, as the library's rule tests state them."""

    def plan(self, text, m, n, k, dtype="bf16", uarch=SMALL, threads=32):
        return plan_of(text, Problem(dtype, m, n, k, threads=threads), uarch, SCHEMA)

    @staticmethod
    def blocks(q):
        return q.unit_tiles == 1 and q.col_groups == 0 and q.domain_threads == 8

    def test_slice_rule(self):
        # As NativeCostModel.MidRowsNarrowBf16TakesTheBlocksSchedule states it: a BF16 slice of
        # 2048 to 8191 rows and N of 384 to 3072 takes the blocks schedule on 31 threads; not
        # from a bf16_blocks_min_m above M, over the row groups an earlier rule gives (the
        # traffic rule's at M 6144 of N 768, K 3072, and those of 32 threads without the
        # makespan and traffic rules), or on a build without the rule.  On 63 threads of
        # 32-core domains N starts at 768.
        for m, n, k in ((2048, 768, 3072), (8191, 3072, 768), (4096, 3072, 768), (2048, 576, 2048)):
            self.assertGreater(self.plan("", m, n, k, threads=31).unit_tiles, 0, (m, n, k))
        self.assertEqual(self.plan("", 2048, 576, 2048, uarch=LARGE, threads=63).unit_tiles, 0)
        self.assertGreater(self.plan("", 2048, 768, 3072, uarch=LARGE, threads=63).unit_tiles, 0)
        for m, n, k in ((1024, 768, 3072), (8192, 768, 3072), (4096, 288, 1536), (2048, 4096, 1024)):
            self.assertEqual(self.plan("", m, n, k, threads=31).unit_tiles, 0, (m, n, k))
        self.assertEqual(self.plan("bf16_blocks_min_m=4096", 2048, 768, 3072, threads=31).unit_tiles, 0)
        self.assertGreater(self.plan("bf16_blocks_min_m=4096", 4096, 3072, 768, threads=31).unit_tiles, 0)
        traffic = self.plan("", 6144, 768, 3072, threads=31)
        self.assertGreater(traffic.col_groups, 0)
        self.assertEqual(traffic.unit_tiles, 0)
        groups = self.plan("makespan=0,traffic_groups=0", 4096, 768, 4096)
        self.assertGreater(groups.col_groups, 0)
        self.assertEqual(groups.unit_tiles, 0)
        older = plan_of("", Problem("bf16", 2048, 768, 3072, threads=31), SMALL, OLDER)
        self.assertEqual(older.unit_tiles, 0)

    def test_rule_examples(self):
        # 32 threads over 8-core domains are 4 domains.  BF16, K = 14336: a quarter of
        # the source is 28 MiB, the B slab 896 KiB.
        b = self.plan("", 4096, 4096, 14336)
        self.assertTrue(self.blocks(b))
        self.assertLess(b.kc, 14336)
        self.assertIsNone(PL.validate_plan(b, Problem("bf16", 4096, 4096, 14336), SCHEMA))
        for m, n, k in ((4096, 5120, 32768), (4096, 4096, 4096), (512, 4096, 14336)):
            self.assertFalse(self.blocks(self.plan("", m, n, k)), (m, n, k))
        self.assertTrue(self.blocks(self.plan("", 1024, 4096, 14336)))
        self.assertFalse(self.blocks(self.plan("bf16_blocks_min_m=2048", 1024, 4096, 14336)))
        self.assertEqual(self.plan("", 4096, 4096, 14336, uarch=LARGE).unit_tiles, 0)
        self.assertEqual(self.plan(RULES_OFF, 4096, 4096, 14336).unit_tiles, 0)
        self.assertEqual(self.plan("blocks=0", 4096, 4096, 14336).unit_tiles, 0)
        # INT8: the slice of K = 4096 takes it from int8_blocks_min_m rows.
        i = self.plan("", 4096, 4096, 4096, "s8")
        self.assertTrue(self.blocks(i))
        self.assertIsNone(PL.validate_plan(i, Problem("s8", 4096, 4096, 4096), SCHEMA))
        self.assertTrue(self.blocks(self.plan("", 2048, 4096, 4096, "s8")))
        # A tile whose B slab over all of K is below L1 (32 x 1024 bytes) takes it from half as many rows more.
        self.assertFalse(self.blocks(self.plan("", 2048, 4096, 1024, "s8")))
        self.assertTrue(self.blocks(self.plan("", 3072, 4096, 1024, "s8")))
        # An L3 domain of more than 16 cores takes it from half as many rows more.
        self.assertEqual(self.plan("", 2048, 4096, 4096, "s8", uarch=LARGE, threads=64).unit_tiles, 0)
        q = self.plan("", 3072, 4096, 4096, "s8", uarch=LARGE, threads=64)
        self.assertEqual((q.unit_tiles, q.domain_threads), (1, 32))
        self.assertFalse(self.blocks(self.plan("", 1024, 4096, 4096, "s8")))
        # A set int8_blocks_min_m takes it from that many rows for every tile.
        self.assertEqual(PL.builtin_params(SCHEMA)["int8_blocks_min_m"], -1)
        self.assertTrue(self.blocks(self.plan("int8_blocks_min_m=1024", 1024, 4096, 4096, "s8")))
        self.assertTrue(self.blocks(self.plan("int8_blocks_min_m=2048", 2048, 4096, 1024, "s8")))
        self.assertFalse(self.blocks(self.plan("int8_blocks_min_m=3072", 2048, 4096, 4096, "s8")))
        self.assertTrue(self.blocks(self.plan("int8_blocks_min_m=3072", 3072, 4096, 1024, "s8")))
        q = self.plan("int8_blocks_min_m=2048", 2048, 4096, 4096, "s8", uarch=LARGE, threads=64)
        self.assertEqual((q.unit_tiles, q.domain_threads), (1, 32))
        self.assertFalse(self.blocks(self.plan("", 4096, 4096, 14336, "s8")))
        # A pinned schedule or col_groups keeps its own plan.
        self.assertEqual(self.plan("schedule=slice", 4096, 4096, 14336).unit_tiles, 0)
        self.assertEqual(self.plan("col_groups=8", 4096, 4096, 14336).col_groups, 8)
        # The narrow-N rule replaces only plans without the blocks schedule.
        narrow = self.plan("", 1024, 64, 9216)
        self.assertEqual((narrow.nr, narrow.unit_tiles), (32, 1))
        self.assertEqual(self.plan("blocks=0", 1024, 64, 9216).nr, 64)
        # A build without the schedule.
        self.assertEqual(plan_of("", Problem("bf16", 4096, 4096, 14336), SMALL, NO_BLOCKS).unit_tiles, 0)

    def test_schedule_and_unit_tiles(self):
        q = self.plan("schedule=blocks", 64, 4096, 4096)
        self.assertEqual((q.unit_tiles, q.col_groups, q.domain_threads, q.n_tiles), (1, 0, 8, 128))
        self.assertEqual(self.plan("schedule=blocks,domain_threads=16", 64, 4096, 4096).domain_threads, 16)
        self.assertEqual(self.plan("schedule=blocks,unit_tiles=4096", 4096, 4096, 4096).unit_tiles, 128)  # one K pass
        self.assertEqual(self.plan("unit_tiles=4", 64, 4096, 4096).unit_tiles, 0)  # a pin of the schedule only
        # BF16 K passes keep the accumulators of every tile of a unit; one K pass, those of a row call.
        k = self.plan("schedule=blocks,unit_tiles=4", 4096, 4096, 14336)
        self.assertEqual((k.kc, k.scratch_floats), (8192, k.mb * k.nr * 4))
        one = self.plan("schedule=blocks,unit_tiles=4", 4096, 4096, 4096)
        self.assertEqual((one.kc, one.scratch_floats), (4096, one.mr * one.nr))
        s = self.plan("schedule=blocks,unit_tiles=4", 4096, 4096, 4096, "s8")
        self.assertEqual(s.scratch_floats, s.mb * s.nr)
        for text in ("schedule=blocks,col_groups=0", "schedule=blocks,col_groups=8"):
            with self.assertRaises(ValueError):
                parse_settings(text, SCHEMA)
        with self.assertRaises(ValueError):
            parse_settings("schedule=blocks", NO_BLOCKS)
        p, b = Problem("bf16", 4096, 4096, 14336), self.plan("", 4096, 4096, 14336)
        for change in (dict(unit_tiles=129), dict(unit_tiles=-1), dict(domain_threads=0), dict(col_groups=8)):
            self.assertIn("unit_tiles", PL.validate_plan(dataclasses.replace(b, **change), p, SCHEMA), change)
        self.assertIn("scratch", PL.validate_plan(dataclasses.replace(b, unit_tiles=2), p, SCHEMA))

    def test_unit_bound_under_bf16_k_passes(self):
        # A unit keeps at most the tiles whose accumulators fit the bf16_l2_pct share of L2 (512 KiB of
        # 1 MiB: 21 row blocks of 192 x 32 floats), and at least one.
        for text, m, k, units in (("schedule=blocks,unit_tiles=4096", 4096, 14336, 21),
                                  ("unit_tiles=4096", 4096, 14336, 21),
                                  ("schedule=blocks,unit_tiles=4096", 64, 4096, 64),
                                  ("schedule=blocks,unit_tiles=4096,bf16_l2_pct=1", 4096, 14336, 1),
                                  ("schedule=blocks,unit_tiles=4", 4096, 14336, 4)):
            q = self.plan(text, m, 4096, k)
            self.assertLess(q.kc, k, text)
            self.assertEqual((q.unit_tiles, q.scratch_floats), (units, q.mb * q.nr * units), (text, m, k))
            self.assertLessEqual(q.scratch_floats * 4, max(SMALL.l2_bytes // 2, q.mb * q.nr * 4), (text, m, k))
        # One K pass keeps one row call's accumulators, and INT8 one tile's: the unit takes every tile.
        self.assertEqual(self.plan("schedule=blocks,unit_tiles=4096", 4096, 4096, 4096).unit_tiles, 128)
        self.assertEqual(self.plan("schedule=blocks,unit_tiles=4096", 4096, 4096, 14336, "s8").unit_tiles, 128)

    def test_nb_sizes_the_unit_in_columns(self):
        # nb / nr column tiles, at least one: 256 columns at tiles of 16, 32 and 64 columns, one tile
        # below nr; set with unit_tiles, nb replaces it.
        for nr in (16, 32, 64):
            for nb in (16, 48, 256):
                text = "schedule=blocks,nr=%d,nb=%d" % (nr, nb)
                q = self.plan(text, 64, 4096, 4096)
                self.assertEqual((q.nr, q.unit_tiles), (nr, max(1, nb // nr)), text)
                self.assertEqual(self.plan(text + ",unit_tiles=3", 64, 4096, 4096), q, text)
            self.assertEqual(self.plan("schedule=blocks,nr=%d,nb=256" % nr, 64, 4096, 4096).unit_tiles * nr, 256)
        self.assertEqual(self.plan("schedule=blocks,nr=16,nb=256", 64, 4096, 4096, "s8").unit_tiles, 16)
        # The bounds of unit_tiles: n_tiles, and under BF16 K passes the 21 tiles whose accumulators fit
        # half of L2.
        self.assertEqual(self.plan("schedule=blocks,nb=1048576", 4096, 4096, 4096).unit_tiles, 128)
        self.assertEqual(self.plan("schedule=blocks,nb=4096", 4096, 4096, 14336).unit_tiles, 21)
        self.assertEqual(self.plan("schedule=blocks,nb=4096", 4096, 4096, 14336, "s8").unit_tiles, 128)
        # A pin of the schedule only; where the rule takes the call, its unit is nb wide.
        self.assertEqual(self.plan("nb=256", 64, 4096, 4096).unit_tiles, 0)
        self.assertEqual(self.plan("nb=256", 64, 4096, 4096), self.plan("", 64, 4096, 4096))
        b = self.plan("nb=128", 4096, 4096, 14336)
        self.assertEqual((b.nr, b.unit_tiles), (32, 4))
        # The cost model's plans of a unit nb wide and of its tiles are one plan.
        for dtype, m, k in (("bf16", 4096, 14336), ("bf16", 1024, 14336), ("s8", 4096, 4096)):
            q = self.plan("nb=256", m, 4096, k, dtype)
            self.assertEqual(self.plan("unit_tiles=%d" % (256 // q.nr), m, 4096, k, dtype), q, (dtype, m, k))

    def test_rule_changes_only_the_schedule(self):
        changed = 0
        for uarch in (SMALL, LARGE):
            for threads in (8, 32, 64):
                for n, k in SHAPES + ((64, 9216), (4096, 14336)):
                    for m in MS:
                        for dtype in ("bf16", "s8"):
                            p = Problem(dtype, m, n, k, threads=threads)
                            diff = changed_fields(plan_of(only("blocks"), p, uarch), plan_of(RULES_OFF, p, uarch))
                            self.assertLessEqual(diff, set(SCHEDULE), p)
                            changed += bool(diff)
        self.assertGreater(changed, 0)

    def test_signature_and_log(self):
        p = Problem("bf16", 4096, 4096, 14336)
        b, sliced = self.plan("", 4096, 4096, 14336), self.plan("blocks=0", 4096, 4096, 14336)
        sig = PL.effective_signature(b, p)
        self.assertNotEqual(PL.effective_signature(sliced, p), sig)
        self.assertNotEqual(PL.effective_signature(self.plan("unit_tiles=2", 4096, 4096, 14336), p), sig)
        # The blocks walk takes its units from the domains' counters: the traversal does not apply.
        self.assertEqual(PL.effective_signature(self.plan("traversal=n_inner", 4096, 4096, 14336), p), sig)
        log = PL.plan_log_fields(b, p)
        self.assertEqual(log["unit_tiles"], "1")
        self.assertEqual(log["nb"], str(b.nr))
        self.assertEqual(log["domain_threads"], str(b.domain_threads))
        for field in ("unit_tiles", "nb", "domain_threads"):
            self.assertNotIn(field, PL.plan_log_fields(sliced, p))
        self.assertEqual(PL.compare_with_log(b, p, log), [])
        # The line of a build without nb compares on the unit's tiles.
        self.assertEqual(PL.compare_with_log(b, p, {k: v for k, v in log.items() if k != "nb"}), [])
        self.assertEqual(PL.compare_with_log(b, p, dict(log, nb="64")), ["nb: model 32, log 64"])
        # The paired tiles of a gated call keep the unit's columns.
        g = Problem("bf16", 4096, 4096, 14336, epilogue="gated")
        q = plan_of("nb=128", g, SMALL, SCHEMA)
        paired = PL.plan_log_fields(PL.paired_plan(q, g, 64), g)
        self.assertEqual((q.unit_tiles, paired["unit_tiles"], paired["nb"]), (4, "2", "128"))
        self.assertEqual(PL.compare_with_log(q, g, dict(paired, pairing="64")), [])
        # The deal reads the domain size too: a blocks plan of another domain prints another line.
        other = dict(log, domain_threads=str(b.domain_threads * 2))
        self.assertEqual(PL.compare_with_log(b, p, other),
                         ["domain_threads: model %d, log %d" % (b.domain_threads, b.domain_threads * 2)])
        self.assertEqual(PL.compare_with_log(b, p, {k: v for k, v in log.items() if k != "unit_tiles"}),
                         ["unit_tiles: model 1, log 0"])
        self.assertEqual(PL.compare_with_log(sliced, p, dict(PL.plan_log_fields(sliced, p), unit_tiles="1")),
                         ["unit_tiles: model 0, log 1"])


class TestNarrowBlocks(unittest.TestCase):
    """The blocks schedule of narrow BF16 slices, as the library's rule tests state it."""

    def plan(self, text, m, n, k, uarch=SMALL, threads=32, dtype="bf16"):
        return plan_of(text, Problem(dtype, m, n, k, threads=threads), uarch, SCHEMA)

    @staticmethod
    def blocks(q):
        return q.unit_tiles == 1 and q.col_groups == 0 and q.domain_threads == 8 and q.nr == 32

    def test_rule_examples(self):
        # At most two 32-column tiles per 8-core domain of a weight above twice L2 (K 6144): the
        # slice's threads share column tiles, so every domain reads the whole source; the blocks
        # schedule keeps the grid and deals the row blocks per domain.  A weight within twice L2
        # keeps the slice up to K 2048 unless the config names the units (unit_tiles).
        for m in (1024, 2048):
            for n in (224, 256):
                s, q = self.plan("blocks=0", m, n, 6144), self.plan("", m, n, 6144)
                self.assertEqual(s.col_groups, 0)
                self.assertTrue(self.blocks(q), (m, n))
                self.assertEqual((q.mb, q.mr, q.kc, q.threads, q.scratch_floats),
                                 (s.mb, s.mr, s.kc, s.threads, s.scratch_floats))
                self.assertIsNone(PL.validate_plan(q, Problem("bf16", m, n, 6144), SCHEMA))
        for m in (1024, 4096):
            self.assertEqual(self.plan("", m, 96, 1536).unit_tiles, 0, m)
            self.assertTrue(self.blocks(self.plan("unit_tiles=1", m, 96, 1536)), m)
            self.assertTrue(self.blocks(self.plan("nb=32", m, 96, 1536)), m)
        self.assertEqual(self.plan("", 1024, 128, 2048).unit_tiles, 0)
        self.assertTrue(self.blocks(self.plan("", 1024, 128, 4096)))
        # The narrow-N rule's wider tile wins over it.
        n64 = self.plan("", 4096, 64, 2560)
        self.assertEqual((n64.unit_tiles, n64.nr), (0, 64))
        for text, m, n in (("", 4096, 288), ("col_groups=1", 4096, 256), ("", 512, 256)):
            self.assertEqual(self.plan(text, m, n, 1536).unit_tiles, 0, (text, m, n))
        self.assertFalse(self.blocks(self.plan("bf16_blocks_min_m=2048", 1024, 256, 6144)))
        self.assertEqual(self.plan("", 4096, 256, 1536, uarch=LARGE).unit_tiles, 0)
        self.assertEqual(self.plan("", 1024, 256, 1536, dtype="s8").unit_tiles, 0)
        self.assertTrue(self.blocks(self.plan("unit_tiles=1", 4096, 96, 1536, threads=16)))
        self.assertEqual(self.plan("", 4096, 256, 1536, threads=16).unit_tiles, 0)
        self.assertEqual(self.plan("", 4096, 256, 1536, threads=8).unit_tiles, 0)


class TestNoL3(unittest.TestCase):
    """A machine without an L3 (l3_bytes 0) takes none of the L3 rules."""

    def test_l3_rules_stay_off_without_an_l3(self):
        no_l3 = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=0, family_l3_cores=1, l3_domain_cores=8)
        # The L3 row-group test (traffic_groups=0): 24 column tiles for 32 threads.
        p = Problem("bf16", 4096, 768, 4096)
        self.assertEqual(plan_of(RULES_OFF, p, SMALL).col_groups, 8)
        self.assertEqual(plan_of(RULES_OFF, p, no_l3).col_groups, 0)
        traffic = with_l3 = 0
        for dtype in ("bf16", "s8"):
            for m in (256, 1024, 4096):
                for n in (768, 4096):
                    for k in (2048, 8192):
                        q = Problem(dtype, m, n, k)
                        traffic += plan_of(only("traffic_groups"), q, SMALL).col_groups > 0
                        with_l3 += plan_of(only("blocks"), q, SMALL).unit_tiles > 0
                        self.assertEqual(plan_of(only("traffic_groups"), q, no_l3).col_groups, 0)
                        self.assertEqual(plan_of(only("blocks"), q, no_l3).unit_tiles, 0)
        self.assertGreater(traffic, 0)
        self.assertGreater(with_l3, 0)


class TestFamilies(unittest.TestCase):
    """A weight's BF16, FP32 and F16 kernels are the families of its format's routes in the dump."""

    def test_the_formats_kernels(self):
        for d in P.DTYPES:
            ggml, grouped = d in S.GGML_FAMILIES, P.FORMATS[d]["grouped"]
            p = Problem(d, 8, 4096, 4096, int8_scheme="per_group" if ggml else None,
                        group=(P.FORMATS[d]["group"] if ggml else 128) if grouped else 0,
                        scale_bytes=P.FORMATS[d]["scale_bytes"][0] if ggml and grouped else 0)
            self.assertEqual(p.families, tuple(r["family"] for r in P.FORMATS[d]["routes"]), d)
            self.assertEqual((p.bf16, p.f32, p.f16), (d == "bf16", d == "f32", d == "f16"), d)
            # A GGML format runs on the kernels of its storage format, planned by its own family.
            if ggml:
                self.assertEqual(p.families, Problem(P.FORMATS[d]["storage"], 8, 4096, 4096,
                                                     int8_scheme=p.int8_scheme, group=p.group,
                                                     scale_bytes=p.scale_bytes).families, d)
                # The GGML format's calls are per-group over its groups with its scale type.
                self.assertEqual((p.int8_scheme, p.group, p.scale_bytes),
                                 ("per_group", P.FORMATS[d]["group"], P.FORMATS[d]["scale_bytes"][0]), d)
                self.assertEqual(p.family, S.GGML_FAMILIES[d], d)
        # A format of the dump on the F16 kernels is an f16 weight whatever its name.
        twin = dict(P.FORMATS["f16"], name="x16")
        with unittest.mock.patch.object(P, "DTYPES", P.DTYPES + ("x16",)), \
                unittest.mock.patch.dict(P.FORMATS, {"x16": twin}), \
                unittest.mock.patch.dict(P.FAMILIES, {"x16": P.format_families(twin)}):
            x = Problem("x16", 8, 4096, 4096, src="f16", dst="f16")
            self.assertEqual((x.bf16, x.f32, x.f16), (False, False, True))


class TestAnyN(unittest.TestCase):
    """A weight of N not a multiple of 32 is planned, matched and logged at its padded width."""

    def test_problem_takes_the_padded_width(self):
        for n in (1, 8, 31, 32, 33, 72, 4096, 4097, 151937):
            for threads in (1, 8, 32):
                for dtype in ("bf16", "s8"):
                    p = Problem(dtype, 33, n, 256, threads=threads)
                    self.assertEqual(p.plan_n, -(-n // 32) * 32)
                    q = builtin(p)
                    self.assertIsNone(PL.validate_plan(q, p, SCHEMA), (n, threads, dtype))
                    self.assertEqual(q.n_tiles * q.nr, p.plan_n)
        # A multiple of 32 is not padded to a wider pack's blocks.
        self.assertEqual(Problem("bf16", 1, 96, 64, pack_nr=64).plan_n, 96)
        self.assertEqual(Problem("bf16", 1, 100, 64, pack_nr=64).plan_n, 128)
        self.assertEqual(plan_cases.Case("-", 49152, 1 << 20, 32 << 20, 8, 8, "s8", "per_channel", 4113, 4096, 8,
                                         32, 32, 0, 0).problem().plan_n, 4128)

    def test_a_case_carries_the_cores_of_its_cpu_set(self):
        # plan_dump's optional last field, the physical cores the process runs on: a case without them is the line
        # of the draws; a team of the case on shared cores plans as the pin of the domain's threads it occupies.
        c = plan_cases.Case("-", 49152, 1 << 20, 32 << 20, 1, 8, "bf16", "per_channel", 4096, 4096, 4096, 48, 32, 0, 0)
        s = c._replace(cores=24)
        self.assertEqual(len(c.line().split()), 15)
        self.assertEqual(s.line(), c.line() + " 24")
        self.assertEqual((c.uarch().physical_cores, s.uarch().physical_cores), (0, 24))
        hp = PL.params_from_config({}, SCHEMA)
        self.assertEqual(PL.heuristic_plan(s.problem(), s.uarch(), hp, SCHEMA),
                         PL.heuristic_plan(s.problem(), s.uarch(), dict(hp, domain_threads=16, shared_cores=True),
                                           SCHEMA))
        self.assertNotEqual(PL.heuristic_plan(s.problem(), s.uarch(), hp, SCHEMA),
                            PL.heuristic_plan(c.problem(), c.uarch(), hp, SCHEMA))

    def test_the_cores_draw(self):
        # The cases and compare commands of the main draw add the cores draw after it, whose cases set the cores
        # below and above their teams; the main draw keeps its lines, and the fixtures leave the cores draw out:
        # the fixture command takes the dump of the cases command without its last CORES_COUNT lines.
        cs = plan_cases.cores_cases()
        self.assertEqual(len(cs), plan_cases.CORES_COUNT)
        self.assertTrue(all(c.cores > 0 for c in cs))
        self.assertGreater(sum(c.cores < c.threads for c in cs), plan_cases.CORES_COUNT // 3)
        self.assertGreater(sum(c.cores >= c.threads for c in cs), plan_cases.CORES_COUNT // 5)
        self.assertTrue(all(c.cores == 0 for c in plan_cases.cases(count=2000)))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(plan_cases.main(["cases", "--count", "3"]), 0)
        self.assertEqual(out.getvalue().splitlines(), [c.line() for c in plan_cases.cases(count=3)])
        dump = ["main"] * 3 + ["cores"] * plan_cases.CORES_COUNT
        self.assertEqual(plan_cases.fixture_dump(dump, 3), ["main"] * 3)
        self.assertEqual(plan_cases.fixture_dump(dump[:3], 3), ["main"] * 3)
        self.assertEqual(plan_cases.fixture_dump(dump[:4], 3), dump[:4])

    def test_a_schema_states_the_families_of_row_groups_of_any_team(self):
        # The schema's families state which take row groups of any team; a dump without that field is of a
        # build where only BF16's do: there an INT8 plan of three groups over 32 threads and 128 column tiles is
        # not legal, and an odd team plans the INT8 groups that divide it.  A dump without formats and families
        # takes the fixture's without that field: BF16's alone in a build of its rules, none in the design's.
        older = Schema(dict(SCHEMA.doc, families=[{k: v for k, v in f.items() if k != "row_groups_any_team"}
                                                  for f in SCHEMA.doc["families"]]))
        bare = Schema({k: v for k, v in SCHEMA.doc.items() if k not in ("formats", "families")}, "no families")
        self.assertTrue(all(PL.any_team_family(f, SCHEMA) for f in SCHEMA.families))
        self.assertEqual([f for f in older.families if PL.any_team_family(f, older)], ["bf16"])
        self.assertEqual([f for f in bare.families if PL.any_team_family(f, bare)], ["bf16"])
        self.assertEqual([f for f in DESIGN.families if PL.any_team_family(f, DESIGN)], [])
        self.assertEqual(sorted(DESIGN.families), sorted(SCHEMA.families))
        self.assertTrue(all(f.row_groups_any_team is None for f in DESIGN.families.values()))
        hp = PL.params_from_config({}, SCHEMA)
        for schema, legal in ((SCHEMA, True), (older, False), (bare, False)):
            p = Problem("s8", 64, 4096, 4096, threads=32)
            q = PL.heuristic_plan(p, DOMAINS8, PL.params_from_config({"col_groups": 3}, schema), schema)
            self.assertEqual(q.col_groups, 3)
            self.assertEqual(PL.validate_plan(q, p, schema) is None, legal, schema.source)
        p = Problem("s8", 8192, 4096, 4096, threads=31)
        self.assertEqual(PL.heuristic_plan(p, DOMAINS8, hp, SCHEMA).col_groups, 8)
        g = PL.heuristic_plan(p, DOMAINS8, PL.params_from_config({}, older), older).col_groups
        self.assertTrue(g == 0 or (31 % g == 0 and 128 % g == 0), g)

    def test_plans_of_any_team_and_machine(self):
        # As NativeTuningPlanDomain.PlansOfAnyTeamAndMachine states it, over fewer shapes.
        hp = PL.params_from_config({}, SCHEMA)
        for dom in (6, 7, 8, 12, 32):
            for cores in (256, 64):
                u = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=(4 * dom) << 20, family_l3_cores=8,
                          l3_domain_cores=dom, physical_cores=cores)
                for n, k in ((4096, 4096), (4128, 4096)):
                    for m in (16, 4096):
                        for t in (37, 61, 127, 65, 97, 129, 191, 255):
                            for dtype in ("bf16", "s8"):
                                p = Problem(dtype, m, n, k, threads=t)
                                q = PL.heuristic_plan(p, u, hp, SCHEMA)
                                where = (dom, cores, dtype, m, n, k, t)
                                self.assertTrue(1 <= q.threads <= t and 0 <= q.col_groups <= min(q.threads, q.n_tiles),
                                                where)
                                self.assertIsNone(PL.validate_plan(q, p, SCHEMA), where)
                                if t > cores:
                                    pin = dict(hp, domain_threads=PL.team_domain_threads(t, u), shared_cores=True)
                                    self.assertEqual(q, PL.heuristic_plan(p, u, pin, SCHEMA), where)


class TestGemv(unittest.TestCase):
    """The fields of an M = 1 call (the planner's m1_fields) and the rules of its threads and blocks
    per GEMV kernel call (native_one_thread, native_gemv_threads, native_gemv_call_blocks)."""

    def test_layout_bytes(self):
        # native_packed_bytes: K groups of a word per column in blocks of 32 columns, s8 column sums,
        # rounded up to 64; a weight of N not whole blocks takes its padded columns.
        for dtype, k, n, want in (("bf16", 4096, 4096, 32 << 20), ("s8", 4096, 4096, (4096 + 4) * 32 * 128),
                                  ("s4", 4096, 4096, 8 << 20), ("f32", 4096, 4096, 64 << 20),
                                  ("f16", 4096, 4096, 32 << 20), ("bf16", 7, 32, 512), ("s8", 7, 100, 12 * 32 * 4),
                                  ("s4", 12, 32, 256), ("f16", 3, 1, 192)):
            p = Problem(dtype, 1, n, k, group=k if dtype == "s4" else 0)
            self.assertEqual(PL.layout_bytes(p, SCHEMA), want, (dtype, k, n))

    def test_builtin_rules(self):
        # Every M = 1 call on the GEMV kernels of its route: on the calling thread for a layout of
        # at most a quarter of L2, else on the plan's team, at most a thread per unit; two blocks
        # per call, four for a float route whose thread's share fits half of L2.
        l2 = UARCH.l2_bytes
        for dtype in ("bf16", "f32", "f16", "s8", "s4"):
            for n, k, threads in ((4096, 4096, 32), (512, 256, 32), (160, 1024, 8), (64, 64, 4), (128, 8192, 32)):
                p = Problem(dtype, 1, n, k, threads=threads, group=k if dtype == "s4" else 0)
                q = PL.builtin_plan(p, UARCH, SCHEMA)
                self.assertEqual((q.gemv, q.gemv_blocks, q.gemv_one_thread_pct), (True, 0, 25), p.label())
                nbytes = PL.layout_bytes(p, SCHEMA)
                one = nbytes <= l2 // 4
                workers = 1 if one else max(1, min(q.threads, -(-n // 32)))
                self.assertEqual((q.one_thread, q.gemv_threads), (one, workers), p.label())
                share = nbytes if workers <= 1 else nbytes // workers
                rows = SCHEMA.route(p).cls == "rows"
                self.assertEqual(q.gemv_call_blocks, (4 if share <= l2 // 2 else 2) if rows else 2, p.label())
                self.assertEqual(PL.gemv_kind(q, p), PL.gemv_kind(dataclasses.replace(q, gemv=True), p))
                two = PL.builtin_plan(p.with_m(2), UARCH, SCHEMA)
                self.assertEqual((two.gemv, two.gemv_one_thread_pct, two.gemv_threads), (False, 0, 0), p.label())

    def test_keys(self):
        p = Problem("bf16", 1, 512, 256)
        q = PL.builtin_plan(p, UARCH, SCHEMA)
        self.assertEqual((q.one_thread, q.gemv_threads, q.gemv_call_blocks), (True, 1, 4))
        off = PL.resolve(p, {"gemv": False}, UARCH, SCHEMA).plan
        self.assertEqual((off.gemv, off.one_thread, off.gemv_threads, PL.gemv_kind(off, p)), (False, True, 0, "none"))
        # Off the GEMV kernels the plan is the tiles' plan.
        tiles = dataclasses.replace(q, gemv=False, gemv_threads=0, gemv_call_blocks=0)
        self.assertEqual(off, tiles)
        team = PL.resolve(p, {"gemv_one_thread_pct": 0}, UARCH, SCHEMA).plan
        self.assertEqual((team.one_thread, team.gemv_threads), (False, 16))
        alone = PL.resolve(Problem("bf16", 1, 4096, 4096), {"gemv_one_thread_pct": 1000}, UARCH, SCHEMA).plan
        self.assertEqual((alone.one_thread, alone.gemv_threads), (False, 32))  # 32 MiB, above 10 L2s
        for b in (1, 2, 3, 4):
            self.assertEqual(PL.resolve(p, {"gemv_blocks": b}, UARCH, SCHEMA).plan.gemv_call_blocks, b)
            s8 = Problem("s8", 1, 4096, 4096)
            self.assertEqual(PL.resolve(s8, {"gemv_blocks": b}, UARCH, SCHEMA).plan.gemv_call_blocks, min(b, 2))

    def test_units_of_gated_calls(self):
        # A gated call's GEMV units: a gate block and its up block where the halves are whole blocks;
        # runs of 16 columns where not (the INT8 and BF16 kernels), or 32-column blocks of staged rows
        # (the f32 and f16 kernels); 32-column blocks for N not whole blocks.
        for dtype, n, units in (("bf16", 1024, 16), ("bf16", 96, 3), ("s8", 2080, 65), ("f32", 1024, 16),
                                ("f32", 96, 3), ("bf16", 100, 4)):
            p = Problem(dtype, 1, n, 1024, threads=64, epilogue="gated")
            q = PL.resolve(p, {"gemv_one_thread_pct": 0}, UARCH, SCHEMA).plan
            self.assertEqual(PL.gemv_units(q, p), units, (dtype, n))
            self.assertEqual(q.gemv_threads, min(q.threads, units), (dtype, n))

    def test_blocks_of_a_kernel_call(self):
        # A kernel call reads whole units: a gated call whose halves pair as whole blocks reads a gate
        # block with its up block, 2 blocks for gemv_blocks 1, 2 or 3 and 4 for 4 (an INT8 or INT4 route
        # 2), as its line says, so 1, 2 and 3 are one schedule there; halves of runs of 16 columns and
        # plain calls read the pin.
        for dtype in ("bf16", "s8", "s4"):
            group = 128 if dtype == "s4" else 0
            g = Problem(dtype, 1, 2048, 1024, threads=4, epilogue="gated", group=group)
            pins = {b: PL.resolve(g, {"gemv_blocks": b}, UARCH, SCHEMA).plan for b in (1, 2, 3, 4)}
            self.assertEqual((PL.paired_width(pins[1], g), PL.gemv_unit_blocks(pins[1], g)), (64, 2), dtype)
            want = [2, 2, 2, 4] if dtype == "bf16" else [2, 2, 2, 2]
            self.assertEqual([pins[b].gemv_call_blocks for b in (1, 2, 3, 4)], want, dtype)
            self.assertEqual([PL.plan_log_fields(pins[b], g)["gemv_blocks"] for b in (1, 2, 3, 4)],
                             [str(b) for b in want], dtype)
            self.assertEqual(len({PL.effective_signature(pins[b], g) for b in (1, 2, 3)}), 1, dtype)
            for n in (2080, 2048):
                p = Problem(dtype, 1, n, 1024, threads=4, epilogue="gated" if n == 2080 else "store", group=group)
                for b in (1, 2, 3, 4):
                    q = PL.resolve(p, {"gemv_blocks": b}, UARCH, SCHEMA).plan
                    self.assertEqual(PL.gemv_unit_blocks(q, p), 1, (dtype, n))
                    self.assertEqual(q.gemv_call_blocks, min(b, 4 if dtype == "bf16" else 2), (dtype, n, b))

    def test_blocks_a_kernel_call_reads(self):
        # A thread whose units are fewer than a kernel call takes reads them in one call: the pins at or
        # above its share run one schedule, which the signature and the synthetic price take.
        p = Problem("bf16", 1, 2048, 4096)
        base = PL.builtin_plan(p, UARCH, SCHEMA)
        self.assertEqual((base.gemv_threads, PL.gemv_units(base, p), base.gemv_call_blocks), (32, 64, 4))
        pins = {b: PL.resolve(p, {"gemv_blocks": b}, UARCH, SCHEMA).plan for b in (1, 2, 3, 4)}
        self.assertEqual([PL.gemv_read_blocks(pins[b], p) for b in (1, 2, 3, 4)], [1, 2, 2, 2])
        # The line names the blocks a kernel call read, not the most the plan allows.
        self.assertEqual([PL.plan_log_fields(q, p)["gemv_blocks"] for q in (base, pins[1], pins[3], pins[4])],
                         ["2", "1", "2", "2"])
        sigs = {PL.effective_signature(q, p) for q in (base, pins[2], pins[3], pins[4])}
        self.assertEqual(len(sigs), 1)
        self.assertNotIn(PL.effective_signature(pins[1], p), sigs)
        self.assertEqual(len({synthetic.model_cost_ms(p, q, UARCH.l2_bytes) for q in (base, pins[2], pins[4])}), 1)

    def test_features_of_the_tiles_at_m1(self):
        # gemv=0 on the calling thread or on the team: two schedules, which the surrogate's features
        # tell apart as the signature does.
        p = Problem("bf16", 1, 512, 256)
        alone = PL.resolve(p, {"gemv": False}, UARCH, SCHEMA).plan
        team = PL.resolve(p, {"gemv": False, "gemv_one_thread_pct": 0}, UARCH, SCHEMA).plan
        self.assertEqual((alone.one_thread, team.one_thread), (True, False))
        self.assertNotEqual(PL.effective_signature(alone, p), PL.effective_signature(team, p))
        fa, ft = PL.plan_features(alone, p), PL.plan_features(team, p)
        self.assertEqual({k for k in fa if fa[k] != ft[k]}, {"one_thread"})

    def test_superblocks_tell_features_apart(self):
        # Plans of no superblock and of superblocks of 2 and 10 row blocks, otherwise the same: features that
        # differ in sb_blocks only.
        p = Problem("bf16", 4096, 4096, 4096, threads=32)
        q = PL.builtin_plan(p, SMALL, SCHEMA)
        f = [PL.plan_features(dataclasses.replace(q, sb_blocks=sb), p) for sb in (0, 2, 10)]
        for a, b in ((f[0], f[1]), (f[1], f[2])):
            self.assertEqual({k for k in a if a[k] != b[k]}, {"sb_blocks"})

    def test_synthetic_price_of_the_tiles_at_m1(self):
        # gemv=0 on the calling thread: one worker takes every tile and no team starts, so twice the
        # tiles take twice the time; on the team each thread takes one tile of either.
        price = {}
        for n in (512, 1024):
            p = Problem("bf16", 1, n, 256)
            for pct in (0, 1000):
                q = PL.resolve(p, {"gemv": False, "nr": 32, "gemv_one_thread_pct": pct}, UARCH, SCHEMA).plan
                self.assertEqual((q.one_thread, q.tiles, q.threads), (pct > 0, n // 32, n // 32), (n, pct))
                price[n, pct] = synthetic.model_cost_ms(p, q, UARCH.l2_bytes)
        self.assertAlmostEqual(price[1024, 1000], 2 * price[512, 1000])
        self.assertNotAlmostEqual(price[512, 1000], price[512, 0])


class TestLibraryPlans(unittest.TestCase):
    """The cases of plan_cases.py and the families' fixtures (each family's plans against its fixture are its
    tests: tests/families)."""

    def test_every_case_is_in_its_familys_fixture(self):
        # The families of the weight types are the fixtures'; each fixture holds both sets of the draws of
        # plan_cases.py (a family of a GGML format, those of the GGML draw), and the cases of the families make up
        # each draw.
        self.assertEqual({plan_cases.family_of(d) for d in P.DTYPES}, set(plan_cases.FAMILIES))
        for name, seed, count, nb, draw in (
                ("main", plan_cases.SEED, plan_cases.COUNT, False, ""),
                ("nb", plan_cases.NB_SEED, plan_cases.NB_COUNT, True, ""),
                ("main", plan_cases.GGML_SEED, plan_cases.GGML_COUNT, False, "ggml"),
                ("nb", plan_cases.GGML_NB_SEED, plan_cases.GGML_NB_COUNT, True, "ggml")):
            cs = plan_cases.ggml_cases(seed, count, nb) if draw else plan_cases.cases(seed, count, nb=nb)
            families = [f for f in plan_cases.FAMILIES if (f in plan_cases.GGML_FAMILIES) == bool(draw)]
            for family in families:
                fx = plan_cases.load_fixture(family)
                self.assertEqual((fx["family"], list(fx)[2:]), (family, list(plan_cases.SETS)), family)
                self.assertEqual((fx[name]["seed"], fx[name]["count"], fx[name].get("draw", "")), (seed, count, draw),
                                 (family, name))
            self.assertEqual(sum(len(plan_cases.family_cases(cs, f)) for f in families), count, (name, draw))

    def test_every_kind_of_case_is_a_sizable_share(self):
        # The families' case counts make up those of the draw, where every kind of case, and every weight
        # type, is a sizable share of the cases.
        for ggml, cs in ((False, plan_cases.cases()), (True, list(plan_cases.ggml_cases()))):
            totals = {}
            for family in [f for f in plan_cases.FAMILIES if (f in plan_cases.GGML_FAMILIES) == ggml]:
                for kind, n in plan_cases.load_fixture(family)["main"]["cases"].items():
                    totals[kind] = totals.get(kind, 0) + n
            counts = plan_cases.case_counts(cs)
            self.assertEqual(totals, {k: n for k, n in counts.items() if k in totals}, ggml)
            self.assertEqual(sum(n for k, n in counts.items() if k not in totals), 0, ggml)
            self.assertGreater(min(totals.values()), 1000, ggml)

    def test_cases_of_other_domains(self):
        # The set of L3 domains of 4, 6, 7 and 12 cores, which no fixture holds: the same draw each time, at teams of
        # whole domains, one thread either side of them, odd and prime teams; the mirror plans every case.
        cs = plan_cases.domain_cases(plan_cases.DOMAINS_SEED, 400)
        self.assertEqual(cs, plan_cases.domain_cases(plan_cases.DOMAINS_SEED, 400))
        self.assertEqual({c.dom for c in cs}, set(plan_cases.DOMAINS))
        teams = [(c.threads, c.dom) for c in cs]
        for kind, holds in (("whole domains", lambda t, d: t % d == 0), ("one more", lambda t, d: t % d == 1),
                            ("one fewer", lambda t, d: t % d == d - 1), ("odd", lambda t, d: t % 2),
                            ("prime", lambda t, d: t in plan_cases.PRIMES and t > 2),
                            ("over 128", lambda t, d: t > 128)):
            self.assertGreater(sum(holds(t, d) for t, d in teams), 10, kind)
        # A case line is its 15 columns, then the items of the machine model the case sets: drawn as the other
        # sets draw them, for a share of the cases of the families whose rules read one (the INT8 module's
        # int8_wide_dot, which the INT4 cases read too) and for no other.
        self.assertEqual({len(c.line().split()) - len(c.model) for c in cs}, {15})
        self.assertEqual({plan_cases.family_of(c.dtype) for c in cs if c.model}, {"int8", "int4"})
        self.assertEqual({c.model for c in cs if c.model}, {("int8_wide_dot=1",)})
        lines = [plan_cases.tuner_line(c, SCHEMA) for c in cs]
        self.assertGreater(sum(x.endswith("valid=1") for x in lines), len(cs) // 2)

        # A share of them also sets keys to the values the search offers on the case's team and domain, beyond the
        # main set's pins: among them the domain's own domain_threads and the team's whole-domain threads_cap.
        def searched(c, key):
            v = c.settings().get(key)
            return v is not None and int(v) in value_choices(key, c.problem(), SCHEMA, c.uarch())

        for key in plan_cases.SEARCH_KEYS:
            self.assertGreater(sum(searched(c, key) for c in cs), len(cs) // 20, key)
        self.assertGreater(sum(searched(c, "domain_threads") and c.settings()["domain_threads"] == str(c.dom)
                               for c in cs), 5)
        self.assertGreater(sum(searched(c, "threads_cap") and int(c.settings()["threads_cap"]) % c.dom == 0
                               for c in cs), 5)


class TestSignature(unittest.TestCase):
    def sig(self, p, **cfg):
        return PL.effective_signature(PL.resolve(p, cfg, UARCH, SCHEMA).plan, p)

    def test_equivalent_configs_share_a_signature(self):
        p = Problem("bf16", 8, 4096, 4096)
        base = self.sig(p)
        for cfg in (dict(block_rows=384), dict(traversal="n_inner"), dict(copy_block=128), dict(row_unit=24),
                    dict(tall_rows=8), dict(l3_pct=50)):
            self.assertEqual(self.sig(p, **cfg), base, cfg)  # M=8 < mr: one row block, one call
        s = Problem("s8", 8, 6144, 4096)
        self.assertEqual(self.sig(s, int8_mr=8), self.sig(s))  # 8 rows: one call either way
        self.assertEqual(self.sig(s, int8_l2_pct=100), self.sig(s))  # one call per tile: no K pass

    def test_different_work_differs(self):
        p = Problem("bf16", 8, 4096, 4096)
        base = self.sig(p)
        for cfg in (dict(nr=16), dict(threads_cap=16), dict(mb=4)):
            self.assertNotEqual(self.sig(p, **cfg), base, cfg)
        s = Problem("s8", 64, 6144, 4096)
        self.assertNotEqual(self.sig(s, int8_cw=[16]), self.sig(s))
        self.assertNotEqual(self.sig(s, direct_store=False), self.sig(s))
        self.assertNotEqual(self.sig(s, int8_mr=4), self.sig(s))

    def test_compare_with_log(self):
        p = Problem("s8", 8, 6144, 4096)
        q = builtin(p)
        logged = dict(PL.plan_log_fields(q, p))
        self.assertEqual(PL.compare_with_log(q, p, logged), [])
        logged["nr"] = "16"
        self.assertEqual(len(PL.compare_with_log(q, p, logged)), 1)


if __name__ == "__main__":
    unittest.main()
