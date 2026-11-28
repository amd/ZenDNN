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

import dataclasses
import os
import random
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_cases  # noqa: E402
from helpers import (ACCEL, ACCEL_INT8, ACCEL_ROW_BYTES, ACCEL_ROWS, BF16_SLABS, DESIGN, NEWER, NO_BLOCKS,  # noqa: E402
                     BEFORE_ANY_TEAM, OLDER, RULES_OFF, SCHEMA, UARCH)

from native_brgemm_tuning import cost_model as cm  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning import problems as P  # noqa: E402
from native_brgemm_tuning.backends import synthetic  # noqa: E402
from native_brgemm_tuning.candidates import parse_settings  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402
from native_brgemm_tuning.schema import Schema, Uarch  # noqa: E402

# The cache hierarchies and shapes of the library's rule tests.
SMALL = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1, l3_domain_cores=8)
LARGE = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=128 << 20, family_l3_cores=1, l3_domain_cores=32)
SHAPES = ((32, 64), (96, 4097), (256, 1536), (1024, 1000), (1536, 4096), (3072, 8192), (5120, 32768),
          (14336, 4096), (28672, 4096))
MS = (1, 7, 8, 12, 24, 32, 64, 65, 128, 193, 1031, 3077, 4096, 8192)
GRID = ("nr", "mr", "mb", "m_blocks", "n_tiles", "threads")
EVERY_RULE = RULES_OFF.replace("=0", "=1")
PASS = ("kc", "int8_pass_quads")
SCHEDULE = ("col_groups", "unit_tiles", "domain_threads")


def builtin(p):
    return PL.builtin_plan(p, UARCH, SCHEMA)


def with_cfg(p, **cfg):
    return PL.heuristic_plan(p, UARCH, PL.params_from_config(cfg, SCHEMA), SCHEMA)


def rules_off(p, **cfg):
    return with_cfg(p, **dict(parse_settings(RULES_OFF, SCHEMA), **cfg))


def plan_of(text, p, uarch=SMALL, schema=SCHEMA):
    return PL.heuristic_plan(p, uarch, PL.params_from_config(parse_settings(text, schema), schema), schema)


def only(rule):
    """Every rule switch off but rule's."""
    return RULES_OFF.replace(rule + "=0", rule + "=1")


def changed_fields(a, b):
    return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}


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
            # A build without the rule keys plans so.
            self.assertEqual(PL.builtin_plan(p, UARCH, DESIGN), q, p)

    def test_int8_rows_are_clamped_to_the_kernels(self):
        q = builtin(Problem("s8", 8, 6144, 4096))
        self.assertEqual((q.int8_rows_nv1, q.int8_rows_nv2), (12, 12))
        self.assertEqual(q.int8_pass_budget, UARCH.l2_bytes // 2)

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
                  dict(col_groups=3), dict(col_groups=4096), dict(row_unit=0), dict(int8_cw_mask=2),
                  dict(int8_rows_nv2=13), dict(int8_pass_quads=-1), dict(scratch_floats=1)]
        for change in broken:
            r = dataclasses.replace(q, **change)
            if "nr" in change:
                r = dataclasses.replace(r, n_tiles=p.n // change["nr"], scratch_floats=r.mb * change["nr"])
            self.assertIsNotNone(PL.validate_plan(r, p, SCHEMA), change)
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

    def test_int8_pass_quads(self):
        q = dataclasses.replace(rules_off(Problem("s8", 64, 4096, 4096)), int8_pass_budget=4096)
        self.assertEqual(PL.int8_pass_quads(q, 1024, 32, 6, 12), 1024)  # one row call: all of K
        self.assertEqual(PL.int8_pass_quads(q, 1024, 32, 24, 12), 23)  # 4096 // (4 * 44) = 23 per pass: 45 passes
        self.assertEqual(PL.int8_pass_quads(dataclasses.replace(q, int8_pass_quads=100), 1024, 32, 24, 12), 100)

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

        self.assertEqual(PL.rule_switches(PL.BUILTIN_PARAMS), (True,) * 8)
        self.assertEqual(rules(""), (True,) * 8)
        self.assertEqual(rules(RULES_OFF), (False,) * 8)
        self.assertEqual(rules("l1_pass=0"), (True, False, True, True, True, True, True, True))
        self.assertEqual(rules(only("traffic_groups")), (False, False, True, False, False, False, False, False))
        self.assertEqual(rules("bf16_narrow_n=0,blocks=0"), (True, True, True, True, False, True, True, False))
        self.assertEqual(rules("bf16_superblock=0"), (True, True, True, True, True, True, False, True))
        # A pinned traversal leaves the switches as they are.
        self.assertEqual(rules("traversal=m_inner"), (True,) * 8)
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
            self.assertEqual(PL.builtin_plan(p, SMALL, DESIGN), off, p)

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
            # The busiest slice of the m_inner order, tile by tile; the longer slices spread as the library does.
            busiest, t0, err = 0, 0, 0
            per, extra = divmod(m * n_tiles, workers)
            for _w in range(workers):
                err += extra
                size = per + (err >= workers)
                err -= workers if err >= workers else 0
                work = sum(PL.tile_work(nr, M - (m - 1) * mb if t % m == m - 1 else mb, by_bytes)
                           for t in range(t0, t0 + size))
                busiest, t0 = max(busiest, work), t0 + size
            self.assertEqual(PL.slice_makespan(g, M, workers, by_bytes), busiest, (g, M, workers, by_bytes))
            bound = rng.randint(1, busiest + 2)
            got = PL.slice_makespan(g, M, workers, by_bytes, bound)
            self.assertEqual(got < bound, busiest < bound)
            if busiest < bound:
                self.assertEqual(got, busiest)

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


class TestBf16Rules(unittest.TestCase):
    """Tiles of several slabs (BF16's, and every other type's), the rules
    bf16_alias, bf16_narrow_n, bf16_traversal and bf16_superblock, as the library's rule tests state them."""

    def plan(self, text, m, n, k, dtype="bf16", uarch=SMALL, threads=32):
        return plan_of(text, Problem(dtype, m, n, k, threads=threads), uarch, SCHEMA)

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
            ("K up to 1024, 4 sources fill a domain", 4096, 4096, 1024, 31, "", SMALL, "slice", "n_inner"),
            ("4 sources just short of a domain", 4096, 4096, 1022, 31, "", SMALL, "slice", "m_inner"),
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
            ("no L3", 4096, 4096, 1024, 31, "", no_l3, "slice", "m_inner"),
            ("switch off", 4096, 4096, 1024, 31, "bf16_traversal=0", SMALL, "slice", "m_inner"),
            ("m_inner pinned", 4096, 4096, 1024, 31, "traversal=m_inner", SMALL, "slice", "n_inner"),
            ("n_inner pinned, switch off", 4096, 4096, 1024, 31, "bf16_traversal=0,traversal=n_inner", SMALL,
             "slice", "n_inner"),
        )
        for what, m, n, k, threads, pin, uarch, schedule, want in cases:
            q = self.plan(pin, m, n, k, uarch=uarch, threads=threads)
            got = "blocks" if q.unit_tiles > 0 else "row_groups" if q.col_groups > 0 else "slice"
            self.assertEqual((got, q.traversal), (schedule, want), what)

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

    def test_traffic_rule_keeps_the_dividing_grid_outside_bf16(self):
        # As NativeCostModel.TrafficRuleKeepsTheDividingGridOutsideBf16 states it for INT8: row groups of
        # the domain's 8 threads at 32 threads and one per thread at 31; FP32 stays a slice at both.
        self.assertEqual([self.plan("", 8192, 4096, 4096, "s8", threads=t).col_groups for t in (32, 31)], [8, 1])
        self.assertEqual([self.plan("", 8192, 4096, 4096, "f32", threads=t).col_groups for t in (32, 31)], [0, 0])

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

    def test_wide_int8_tiles_pass_and_pair_at_their_width(self):
        # The calls of an INT8 tile of several slabs take each row call in turn, so its L1 pass covers
        # the tile's columns (native_int8_pass_cols); a gated call pairs its halves at the pinned width.
        p = Problem("s8", 64, 4096, 4096)
        narrow, wide = plan_of("nr=32,mb=64", p, SMALL, SCHEMA), plan_of("nr=128,mb=64", p, SMALL, SCHEMA)
        self.assertEqual((cm.int8_pass_cols(narrow), cm.int8_pass_cols(wide)), (32, 128))
        self.assertGreater(narrow.int8_pass_quads, wide.int8_pass_quads)
        self.assertGreater(wide.int8_pass_quads, 0)
        self.assertNotEqual(PL.effective_signature(wide, p), PL.effective_signature(
            plan_of("nr=128,mb=64,int8_l2_pct=1,l1_pass=0", p, SMALL, SCHEMA), p))
        self.assertEqual(cm.int8_pass_cols(plan_of("nr=32,int8_cw=16", p, SMALL, SCHEMA)), 16)
        g = Problem("s8", 16, 4096, 4096, epilogue="gated")
        q = plan_of("nr=128", g, SMALL, SCHEMA)
        self.assertEqual(PL.paired_plan(q, g, 128), q)
        self.assertEqual(PL.compare_with_log(q, g, dict(PL.plan_log_fields(q, g), pairing="128")), [])
        # Its paired tiles take that pass too; tiles the pairing widened take the plan's pass of one call.
        d = plan_of("nr=32", g, SMALL, SCHEMA)
        self.assertEqual((cm.int8_pass_cols(PL.paired_plan(q, g, 128)), cm.int8_pass_cols(PL.paired_plan(d, g, 64))),
                         (128, 32))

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
                 (only("bf16_traversal"), {"traversal"}), (only("bf16_superblock"), {"sb_blocks"}))
        changed = {r: 0 for r, _ in rules}
        for uarch in (SMALL, LARGE):
            for threads in (8, 32, 64):
                for n, k in SHAPES + ((64, 2560), (128, 2560), (192, 2048)):
                    for m in MS:
                        for dtype in ("bf16", "s8"):
                            p = Problem(dtype, m, n, k, threads=threads)
                            base = plan_of(RULES_OFF, p, uarch, SCHEMA)
                            for text, fields in rules:
                                diff = changed_fields(plan_of(text, p, uarch, SCHEMA), base)
                                self.assertLessEqual(diff, fields, (text, p))
                                changed[text] += bool(diff)
                            q = plan_of("", p, uarch, SCHEMA)
                            self.assertEqual(q, plan_of(EVERY_RULE, p, uarch, SCHEMA), p)
                            self.assertIsNone(PL.validate_plan(q, p, SCHEMA), p)
        self.assertTrue(all(changed.values()), changed)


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
        # The row groups of a team that is not a multiple of the domain, the blocks of a padded N and the
        # slice of a small weight are the build's with the key; before, the slice, the slice and the traffic
        # rule's row groups.
        for shape, threads, field, now, before in (((4096, 8192, 1024), 31, "col_groups", 8, 0),
                                                   ((16384, 30522, 128), 31, "unit_tiles", True, False),
                                                   ((100352, 128, 1024), 32, "col_groups", 0, 4)):
            got = [getattr(self.plan(s, "", *shape, threads=threads), field) for s in (SCHEMA, BEFORE_ANY_TEAM)]
            if field == "unit_tiles":
                got = [g > 0 for g in got]
            self.assertEqual(got, [now, before], shape)

    def test_dump_line_without_sb_blocks(self):
        p = Problem("bf16", 4096, 4096, 1024, threads=31)
        q = PL.builtin_plan(p, SMALL, SCHEMA)
        self.assertIn(" sb_blocks=", plan_cases.plan_line(p, q, True))
        line = plan_cases.plan_line(p, q, True, sb=False)
        self.assertNotIn("sb_blocks", line)
        self.assertIn("traversal=%s scratch=" % q.traversal, line)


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
            p = Problem(d, 8, 4096, 4096, group=128 if P.FORMATS[d]["grouped"] else 0)
            self.assertEqual(p.families, tuple(r["family"] for r in P.FORMATS[d]["routes"]), d)
            self.assertEqual((p.bf16, p.f32, p.f16), (d == "bf16", d == "f32", d == "f16"), d)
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
    """plan.py against the library's plans for plan_cases.py's random problems, machines and configs."""

    def check_digests(self, fx, lines, flag=""):
        got = plan_cases.digests(lines, fx["chunk"])
        bad = [i for i, (a, b) in enumerate(zip(got, fx["sha256"])) if a != b]
        self.assertEqual((len(got), bad), (len(fx["sha256"]), []),
                         "cases %s differ from the library (plan_cases.py compare%s <dump> shows the fields)" % (
                             ", ".join("%d-%d" % (i * fx["chunk"], (i + 1) * fx["chunk"] - 1) for i in bad), flag))

    @staticmethod
    def schema_of(fx):
        """The fixture's schema with the kernel kinds of the machine that made the plans: the kernels
        of an f16 call follow the ISA."""
        return Schema(dict(SCHEMA.doc, kernels=[k for k in SCHEMA.doc["kernels"] if k["kind"] in fx["kernels"]]))

    def test_plans_match_the_library(self):
        fx = plan_cases.load_fixture()
        cs = plan_cases.cases(fx["seed"], fx["count"])
        self.assertEqual(plan_cases.case_counts(cs), fx["cases"])
        # Every kind of case, and every weight type, is a sizable share of the cases.
        self.assertGreater(min(fx["cases"].values()), 1000)
        schema = self.schema_of(fx)
        lines = [plan_cases.tuner_line(c, schema) for c in cs]
        # Tiles of slabs of every kernel kind are among the legal plans.
        wide = {x.split(" kind=")[1].split()[0] for x in lines
                if x.endswith("valid=1") and (" nr=64 " in x or " nr=128 " in x)}
        self.assertEqual(wide, {"bf16", "int8", "int4", "f32", schema.kind_of("f16")})
        self.check_digests(fx, lines)

    def test_nb_plans_match_the_library(self):
        fx = plan_cases.load_fixture(plan_cases.NB_FIXTURE)
        cs = plan_cases.cases(fx["seed"], fx["count"], nb=True)
        self.assertEqual(plan_cases.case_counts(cs), fx["cases"])
        self.assertTrue(all("nb" in c.settings() for c in cs))
        schema = self.schema_of(fx)
        lines = [plan_cases.tuner_line(c, schema) for c in cs]
        self.assertGreater(sum(" unit_tiles=0 " not in x and x != "BADCFG" for x in lines), len(cs) // 4)
        self.check_digests(fx, lines, " --nb")

    def test_each_f16_kernel_family_has_a_fixture(self):
        # plan_check.json plans f16 calls on the F16_PH kernels, plan_check_nb.json on the F16 kernels
        # (a machine without AVX512-FP16, or ZENDNNL_MATMUL_NATIVE_F16_ACCUM=f32).
        main, nb = plan_cases.load_fixture(), plan_cases.load_fixture(plan_cases.NB_FIXTURE)
        self.assertEqual(("f16" in main["kernels"], "f16_ph" in main["kernels"]), (True, True))
        self.assertEqual(("f16" in nb["kernels"], "f16_ph" in nb["kernels"]), (True, False))
        self.assertEqual(self.schema_of(main).kind_of("f16"), "f16_ph")
        self.assertEqual(self.schema_of(nb).kind_of("f16"), "f16")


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

    def test_every_tile_signs_the_k_passes_of_its_calls(self):
        def sig(text, p):
            return PL.effective_signature(plan_of(text, p), p)

        # N 1000 pads to 1024: its tiles of 128 columns take 4 passes of 256 quads under the budgets of
        # 14 and 15% of the L2, but the tail tile's 104 columns take their calls one at a time, and its
        # calls of 32 columns take 2 passes, then 1.
        base = "nr=128,mb=32,int8_mr=6,l1_pass=0"
        p = Problem("s8", 64, 1000, 4096)
        self.assertEqual(PL.int8_turn_runs(plan_of(base, p), p, False), [(16, 1, 16), (32, 1, 32), (32, 4, 128)])
        self.assertNotEqual(sig(base + ",int8_l2_pct=14", p), sig(base + ",int8_l2_pct=15", p))
        # On pack blocks of 64 columns, the calls of every other tile of 32 start in the middle of a
        # block and size their pass at 64 columns: 2 passes under a budget of 256 KiB, 1 under 512.
        base = "nr=32,mb=32,int8_mr=6,l1_pass=0"
        p = Problem("s8", 64, 4096, 4096, pack_nr=64)
        self.assertEqual(PL.int8_turn_runs(plan_of(base, p), p, False), [(32, 1, 32), (32, 1, 64)])
        self.assertNotEqual(sig(base, p), sig(base + ",int8_l2_pct=25", p))
        self.assertEqual(sig(base, dataclasses.replace(p, pack_nr=32)),
                         sig(base + ",int8_l2_pct=25", dataclasses.replace(p, pack_nr=32)))

    def test_compare_with_log(self):
        p = Problem("s8", 8, 6144, 4096)
        q = builtin(p)
        logged = dict(PL.plan_log_fields(q, p))
        self.assertEqual(PL.compare_with_log(q, p, logged), [])
        logged["nr"] = "16"
        self.assertEqual(len(PL.compare_with_log(q, p, logged)), 1)


if __name__ == "__main__":
    unittest.main()
