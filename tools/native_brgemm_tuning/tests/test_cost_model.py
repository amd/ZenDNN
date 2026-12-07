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
"""The cost model's mirror and the model's choices, as the library's NativeCostModel tests
state them: its prices, the machine model and the lines of gated calls (each family's choices are its tests:
tests/families)."""

import dataclasses
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import DOMAINS8, DOMAINS16, DOMAINS32, SCHEMA, bf16, params, plan  # noqa: E402

from native_brgemm_tuning import candidates as C  # noqa: E402
from native_brgemm_tuning import cost as CM  # noqa: E402
from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402
from native_brgemm_tuning.schema import Dot, SchemaError, Uarch  # noqa: E402


class TestPrices(unittest.TestCase):
    def test_memory_rate_and_tall_price(self):
        hp = params()
        self.assertEqual(CM.mem_cycles(DOMAINS8, hp), 2400.0 / math.sqrt(8.0))
        self.assertEqual(CM.mem_cycles(DOMAINS32, hp), 2400.0 / math.sqrt(32.0))
        self.assertEqual(CM.mem_cycles(DOMAINS32, params("domain_threads=8")), 2400.0 / math.sqrt(8.0))
        self.assertEqual(CM.mem_cycles(DOMAINS8, params("cm_mem_cycles=300")), 300.0)
        self.assertEqual((CM.tall_pct(DOMAINS8, hp), CM.tall_pct(DOMAINS32, hp)), (0.0, 25.0))
        # The strict comparison: a core streams slower than its share only below cm_stream_cycles;
        # the derived rate of 16 threads to a domain is the tie.
        self.assertEqual([CM.core_streams(u, hp) for u in (DOMAINS8, DOMAINS32)], [False, True])
        self.assertFalse(CM.core_streams(DOMAINS8, params("domain_threads=16")))

    def test_teams_of_whole_domains_and_one_more_thread(self):
        # As NativeCostModel.TeamsOfWholeDomainsAndOneMoreThread states it.
        hp = params()

        def cycles(t):
            p = bf16(8, 4096, 4096, threads=t)
            q = plan(DOMAINS8, p)
            self.assertEqual((q.threads, q.col_groups), (t, 0))
            return CM.plan_cost(q, p, DOMAINS8, hp, SCHEMA).cycles

        self.assertLessEqual(cycles(33), cycles(32))
        self.assertLessEqual(cycles(65), cycles(64))
        self.assertLessEqual(cycles(97), cycles(96) * (100 + hp["cm_gain_pct"]) / 100.0)

    def test_domains_stream_at_the_price_of_their_threads(self):
        """The threads of an L3 domain stream at the link's time per KiB for them, at least the one-core rate, a
        full domain at cm_mem_cycles, and every domain at cm_mem_cycles priced as full domains
        (NativeCostModel.DomainsStreamAtThePriceOfTheirThreads)."""
        hp = params()
        for u, dt in ((DOMAINS8, 8), (DOMAINS32, 32)):
            mem = CM.mem_cycles(u, hp)
            one_core = min(float(CM.stream_cycles(u, hp)), mem)
            for t in range(1, dt + 1):
                p = bf16(8, 4096, 4096, t)
                q = plan(u, p)
                self.assertEqual(q.col_groups, 0, t)
                c = CM.plan_cost(q, p, u, hp, SCHEMA)
                want = mem if t >= dt else max(one_core, mem * t / dt)
                self.assertAlmostEqual(c.stream / c.stream_kib, want, delta=1e-9 * want, msg=(dt, t))
                f = CM.plan_cost(q, p, u, hp, SCHEMA, True)
                self.assertAlmostEqual(f.stream / f.stream_kib, mem, delta=1e-9 * mem, msg=(dt, t))
        slow_core = params("cm_stream_cycles=1")
        for t in (8, 16, 24, 32, 64):
            for m in (8, 64, 1024):
                p = bf16(m, 4096, 4096, t)
                q = plan(DOMAINS8, p)
                self.assertEqual(CM.plan_cost(q, p, DOMAINS8, hp, SCHEMA).cycles,
                                 CM.plan_cost(q, p, DOMAINS8, slow_core, SCHEMA).cycles, (t, m))

    def test_shared_cores_keep_the_domains_link(self):
        # As NativeCostModel.SharedCoresKeepTheDomainsLink states it.
        u = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=24 << 20, family_l3_cores=1, l3_domain_cores=6,
                  physical_cores=24)
        hp = params()
        shared = dict(params("domain_threads=12"), shared_cores=True)
        self.assertEqual((CM.link_threads(u, shared), CM.link_threads(u, params("domain_threads=12"))), (6, 12))
        self.assertEqual(CM.mem_cycles(u, shared), CM.mem_cycles(u, hp))
        self.assertEqual(CM.tall_pct(u, shared), CM.tall_pct(u, hp))
        self.assertEqual(CM.core_streams(u, shared), CM.core_streams(u, hp))
        self.assertLess(CM.mem_cycles(u, params("domain_threads=12")), CM.mem_cycles(u, hp))
        mem = CM.mem_cycles(u, hp)
        p = bf16(16, 4608, 4096, 48)
        q = plan(u, p)
        self.assertEqual(q.col_groups, 0)
        a = CM.plan_cost(q, p, u, shared, SCHEMA)
        b = CM.plan_cost(q, p, u, params("domain_threads=6"), SCHEMA)
        self.assertAlmostEqual(a.stream / a.stream_kib, 2 * mem, delta=1e-9 * mem)
        self.assertAlmostEqual(b.stream / b.stream_kib, mem, delta=1e-9 * mem)

    def test_one_core_rate_bounds_the_cores_of_a_domain(self):
        # As NativeCostModel.OneCoreRateBoundsTheCoresOfADomain states it.
        def machine(cores):
            return Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1,
                         l3_domain_cores=8, physical_cores=cores)

        u = machine(1)
        p = bf16(16, 4096, 4096, 8)
        q = plan(u, p)
        self.assertEqual((q.threads, q.col_groups), (8, 0))
        one_core = dict(params("domain_threads=64"), shared_cores=True)
        rate = min(float(CM.stream_cycles(u, one_core)), CM.mem_cycles(u, one_core))
        c = CM.plan_cost(q, p, u, one_core, SCHEMA)
        self.assertAlmostEqual(c.stream / c.stream_kib / 8, rate, delta=1e-9 * rate)
        self.assertGreater(c.memory, c.stream)
        self.assertEqual(c.memory, CM.plan_cost(q, p, u, dict(one_core, cm_sync_tiles=1 << 20), SCHEMA).memory)
        v = machine(32)
        p64 = bf16(16, 4096, 4096, 64)
        pin4 = dict(params("domain_threads=4"), shared_cores=True)
        q64 = plan(v, p64, "domain_threads=4")
        self.assertEqual((q64.threads, q64.col_groups), (64, 0))
        c64 = CM.plan_cost(q64, p64, v, pin4, SCHEMA)
        self.assertAlmostEqual(c64.stream / c64.stream_kib, 2 * rate, delta=1e-9 * rate)

    def test_one_core_floor_reads_the_cores_of_the_workers_places(self):
        # As NativeCostModel.OneCoreFloorReadsTheCoresOfTheWorkersPlaces and the place counts of
        # NativeTuningPlanDomain.WorkersUseTheL2CachesOfTheirCores state them.
        table = tuple(range(1, 13))
        self.assertEqual([CM.places_threads_cores(w, t, c) for w, t, c in
                          ((32, 48, (16, 32)), (48, 48, (16, 32)), (8, 8, (1,)), (8, 16, table))], [24, 32, 1, 4])

        def machine(domain, cores, mem=0):
            return Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1,
                         l3_domain_cores=domain, physical_cores=cores, mem_cycles=mem)

        w = machine(6, 12, 1200)
        p = bf16(16, 4096, 4096, 16)
        q = plan(w, p, "threads_cap=8")
        self.assertEqual((q.threads, q.col_groups), (8, 0))
        shared = dict(params(), domain_threads=8, shared_cores=True)
        one = min(float(CM.stream_cycles(w, shared)), CM.mem_cycles(w, shared))
        a = CM.plan_cost(q, p, w, dict(shared, place_cores=table), SCHEMA)
        b = CM.plan_cost(q, p, w, shared, SCHEMA)
        self.assertAlmostEqual(a.stream / a.stream_kib, 2 * one, delta=1e-9 * one)
        self.assertLess(b.stream / b.stream_kib, a.stream / a.stream_kib)
        v = machine(8, 16)
        p32 = bf16(16, 4096, 4096, 32)
        q32 = plan(v, p32)
        self.assertEqual((q32.threads, q32.col_groups), (32, 0))
        by_core = tuple(range(1, 17))
        halves = dict(params(), domain_threads=16, shared_cores=True, place_cores=by_core)
        link = CM.mem_cycles(v, halves) * (16.0 / 8)
        c = CM.plan_cost(q32, p32, v, halves, SCHEMA)
        self.assertAlmostEqual(c.stream / c.stream_kib, link, delta=1e-9 * link)

    def test_the_calibrated_memory_term_on_shared_cores(self):
        # The probe's DRAM point of a domain's cores, 8 threads on the siblings of 4 cores of an 8-core domain at
        # 3.00 B/cycle a thread, gives cm_mem_cycles 341 and the model's mem_cycles 964, 341 times the square root
        # of the domain's 8 cores: the memory term reads 341 back over those cores (both rounded to whole cycles),
        # and a full domain's link takes a KiB in 341 / 8 cycles, as the point measured it, whether its 8 threads
        # take a core each or its 16 threads share them, each streaming its half share at twice the price.
        import copy

        from op_perf_utility.common.ceilings import Ceilings
        from op_perf_utility.matmul.calibrate import calibrate
        from op_perf_utility.tests.helpers import example_doc

        doc = copy.deepcopy(example_doc())
        doc["run"] = dict(doc["run"], threads=16, team_cores=8, domain_threads=8)
        doc["bandwidth"] = [b for b in doc["bandwidth"] if b["level"] != "dram"] + [
            {"level": "dram", "threads": n, "bytes_per_thread": 1 << 26, "gbps": g, "domains": 1, "cores": k}
            for n, g, k in ((1, 24.0, 1), (8, 60.0, 4), (16, 100.0, 8))]
        cal = calibrate(Ceilings(doc, "shared"), threads=16, domain_threads=8)
        self.assertEqual(cal.common["cm_mem_cycles"], 341)
        model = cal.uarch_override()
        self.assertIn("mem_cycles=964,", model)
        u = Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=1, l3_domain_cores=8,
                  physical_cores=8).with_overrides(model)
        measured = 1024.0 / (60.0 / 8 / 2.5) / 8
        for threads, hp in ((8, params()), (16, dict(params("domain_threads=16"), shared_cores=True))):
            self.assertAlmostEqual(CM.mem_cycles(u, hp), 964 / math.sqrt(8.0))
            p = bf16(16, 4096, 4096, threads)
            q = plan(u, p)
            self.assertEqual((q.threads, q.col_groups), (threads, 0))
            c = CM.plan_cost(q, p, u, hp, SCHEMA)
            self.assertAlmostEqual(c.stream / c.stream_kib / threads, measured, delta=5e-3 * measured)

    def test_second_reads_only_where_a_domain_rereads(self):
        hp = params()

        def cost(u, threads, g):
            p = bf16(32, 4096, 4096, threads)
            q = plan(u, p, "cost_model=0,col_groups=%d" % g)
            self.assertEqual(q.col_groups, g)
            return CM.plan_cost(q, p, u, hp, SCHEMA)

        mem32, mem8 = CM.mem_cycles(DOMAINS32, hp), CM.mem_cycles(DOMAINS8, hp)
        rereads = 8 * 256.0 * hp["cm_l3_cycles"]
        own = cost(DOMAINS32, 64, 32)
        self.assertEqual((own.stream_kib, own.stream), (1024.0, 1024.0 * mem32))
        two = cost(DOMAINS32, 64, 16)
        self.assertEqual((two.stream_kib, two.stream), (1024.0, 1024.0 * mem32 + rereads))
        self.assertEqual(cost(DOMAINS32, 32, 16).stream, 1024.0 * mem32 + rereads)
        spans = cost(DOMAINS8, 32, 16)
        self.assertEqual((spans.stream_kib, spans.stream), (2048.0, 2048.0 * mem8))

    def test_other_plans_are_not_priced(self):
        hp = params()
        for p in (Problem("f32", 32, 4096, 4096), Problem("s8", 32, 4096, 4096, int8_scheme="per_group")):
            q = PL.rules_plan(p, DOMAINS8, hp, SCHEMA)
            self.assertEqual(CM.plan_cost(q, p, DOMAINS8, hp, SCHEMA), CM.PlanCost())


class TestRowsOptions(unittest.TestCase):
    """The options of the core's rows steps (RowsPasses, RowsModel), which no row sets yet, on the cases of the
    library's NativeCostModel.OptionsOfTheRowsSteps."""

    def test_the_options_of_the_k_passes(self):
        p = bf16(64, 4096, 4096, threads=8)

        def passes(hp, o):
            c = PL.plan_ctx(p, DOMAINS8, hp, SCHEMA)
            q = PL.rules_plan(p, DOMAINS8, hp, SCHEMA)
            q.kc = p.k
            PL.rows_k_passes(c, q, o)
            return q.kc

        on, off = params(), params("l1_pass=0")
        l1, l2 = passes(on, PL.RowsPasses()), passes(off, PL.RowsPasses())
        self.assertNotEqual(l1, l2, "the block takes the L1 pass")
        self.assertEqual(passes(off, PL.RowsPasses(l1_always=True)), l1)
        self.assertEqual(passes(on, PL.RowsPasses(l1_max_m=p.m - 1)), l2)
        share = PL.RowsPasses(l1_pct=40)
        self.assertEqual(passes(on, share), passes(params("l1_pct=40"), PL.RowsPasses()))
        self.assertNotEqual(passes(on, share), l1)
        # The key's share wins over the family's.
        self.assertEqual(passes(params("l1_pct=60"), share), passes(params("l1_pct=60"), PL.RowsPasses()))

    def test_the_short_rows_option_of_the_model(self):
        # A tile of 16 rows: the rules' 12 rows a call, the model's two calls of 8, kept without short_rows.
        s = bf16(16, 4096, 4096, threads=32)
        hp = params()
        c = PL.plan_ctx(s, DOMAINS32, hp, SCHEMA)
        r = PL.rules_plan(s, DOMAINS32, hp, SCHEMA)
        self.assertEqual(r.mr, 12)
        self.assertEqual(PL.rows_model_plan(c, r, PL.RowsModel()).mr, 8)
        self.assertEqual(PL.rows_model_plan(c, r, PL.RowsModel(short_rows=False)).mr, r.mr)


class TestMachineModel(unittest.TestCase):
    """The prices of each family on its own path, as the library's tile_model_t."""

    def test_each_family_on_its_path(self):
        hp = params("cm_call_cycles=0,cm_tall_pct=0,cm_l2_bytes=4096")
        b, s = bf16(64, 4096, 4096), Problem("s8", 64, 4096, 4096)
        qb, qs = plan(DOMAINS8, b, "cm_call_cycles=0"), plan(DOMAINS8, s, "cm_call_cycles=0")
        fast = DOMAINS8.with_overrides("int8_ipc=4")
        self.assertEqual(CM.plan_cost(qb, b, fast, hp, SCHEMA).core, CM.plan_cost(qb, b, DOMAINS8, hp, SCHEMA).core)
        self.assertLess(CM.plan_cost(qs, s, fast, hp, SCHEMA).core, CM.plan_cost(qs, s, DOMAINS8, hp, SCHEMA).core)
        pinned = params("cm_call_cycles=0,cm_tall_pct=0,cm_l2_bytes=4096,cm_fma_pipes=2")
        self.assertEqual(CM.plan_cost(qs, s, fast, pinned, SCHEMA).core,
                         CM.plan_cost(qs, s, DOMAINS8, pinned, SCHEMA).core)

    def test_unpriced_models_keep_the_pinned_price(self):
        # A model that does not price, whatever its paths: 2 dot products a cycle, so its plans and
        # costs under the default step floor are those of the pins over a model that prices.
        unpriced = DOMAINS8.with_overrides("")
        unpriced.dot = {path: Dot(1.0, 9) for path in unpriced.dot}
        priced = DOMAINS8.with_overrides("fp32_ipc=2")
        self.assertFalse(unpriced.priced)
        self.assertTrue(priced.priced)
        pins = params("cm_fma_pipes=2,cm_fma_lat=6")
        for m, dt in ((2, "s8"), (16, "bf16"), (16, "s8"), (64, "bf16"), (128, "s8")):
            p = Problem(dt, m, 4096, 4096)
            q = PL.heuristic_plan(p, unpriced, params(), SCHEMA)
            self.assertEqual(q, PL.heuristic_plan(p, priced, pins, SCHEMA), (m, dt))
            self.assertEqual(CM.plan_cost(q, p, unpriced, params(), SCHEMA).core,
                             CM.plan_cost(q, p, priced, pins, SCHEMA).core)

    def test_only_a_set_model_prices(self):
        # The class default (the library's model of every CPU) does not price kernels by path,
        # whatever a dump says of its paths and memory terms; a model the environment sets does,
        # and so does a dump of a build without the model, at its fma_ports.
        dump = Uarch.from_dict({"l1d_bytes": 49152, "dot": {"int8": {"ipc": 4.0, "latency": 4}},
                                "dot_source": "default", "mem_cycles": 2400, "stream_cycles": 600})
        self.assertFalse(dump.priced)
        self.assertTrue(dump.with_overrides("int8_ipc=4").priced)
        self.assertTrue(Uarch(dot_source="env").priced)
        self.assertTrue(Uarch.from_dict({"fma_ports": 2}).priced)
        self.assertFalse(Uarch().priced)

    def test_memory_terms_are_the_machines(self):
        u = DOMAINS16.with_overrides("")
        self.assertEqual(CM.mem_cycles(u, params()), 600.0)
        self.assertEqual(CM.stream_cycles(u, params()), 600)
        u = DOMAINS16.with_overrides("mem_cycles=1200,stream_cycles=400")
        self.assertEqual((u.mem_cycles, u.stream_cycles, u.dot_source), (1200, 400, "env"))
        self.assertEqual(CM.mem_cycles(u, params()), 300.0)
        self.assertEqual(CM.stream_cycles(u, params()), 400)
        self.assertTrue(CM.core_streams(u, params()))
        pinned = params("cm_mem_cycles=500,cm_stream_cycles=0")
        self.assertEqual(CM.mem_cycles(u, pinned), 500.0)
        self.assertEqual(CM.stream_cycles(u, pinned), 0)
        self.assertFalse(CM.core_streams(u, pinned))
        for bad in ("mem_cycles=0", "stream_cycles=1.5", "mem_cycles=1048577"):
            with self.assertRaises(SchemaError):
                DOMAINS16.with_overrides(bad)


class TestGatedLines(unittest.TestCase):
    def test_paired_plans(self):
        p = Problem("bf16", 8, 4096, 4096, epilogue="gated")
        q = PL.builtin_plan(p, DOMAINS8, SCHEMA)
        logged = PL.plan_log_fields(PL.paired_plan(q, p, 64), p)
        logged["pairing"] = "64"
        self.assertEqual(PL.compare_with_log(q, p, logged), [])
        logged["pairing"] = "staged"
        self.assertNotEqual(PL.compare_with_log(q, p, logged), [])
        # The tiles of 32 columns pair at 64 here: a line paired at 32 differs on its pairing= alone.
        at32 = dict(PL.plan_log_fields(PL.paired_plan(q, p, 32), p), pairing="32")
        self.assertEqual(PL.compare_with_log(q, p, at32), ["pairing: model 64, log 32"])

    def test_log_pairing(self):
        # The line's pairing=: the width the tiles pair the halves at, or staged where they stage its
        # rows (N not whole 32-column blocks, and an M = 1 f16 or f32 call of halves not whole blocks,
        # whose GEMV kernels read a block's second 16 columns right after its first); none for a call
        # that is not gated.
        for dtype, m, n, want in (("bf16", 8, 4096, "64"), ("s8", 8, 24576, "64"), ("bf16", 8, 4128, "32"),
                                  ("bf16", 8, 4112, "staged"), ("f32", 8, 4096, "64"), ("f16", 8, 4128, "32"),
                                  ("f32", 1, 4096, "64"), ("f32", 1, 4128, "staged"), ("f16", 1, 4128, "staged"),
                                  ("bf16", 1, 4128, "32")):
            p = Problem(dtype, m, n, 4096, epilogue="gated")
            q = PL.builtin_plan(p, DOMAINS8, SCHEMA)
            self.assertEqual(PL.log_pairing(q, p), want, (dtype, m, n))
            self.assertEqual(PL.compare_pairing(want, {"pairing": want}), [])
        store = Problem("bf16", 8, 4096, 4096)
        self.assertIsNone(PL.log_pairing(PL.builtin_plan(store, DOMAINS8, SCHEMA), store))
        self.assertEqual(PL.compare_pairing("64", {"pairing": "staged"}), ["pairing: model 64, log staged"])
        # A side without pairing= is not compared: a store call, or a line of a build before the field.
        self.assertEqual(PL.compare_pairing(None, {"pairing": "64"}), [])
        self.assertEqual(PL.compare_pairing("64", {}), [])

    def test_paired_width(self):
        # native_paired_width: tiles of 64 columns or more keep their width; narrower ones pair at 64 where
        # the 64-column tiles deal out evenly over the team or number 8 per thread, else at 32.  The
        # library's values, at both bounds: 224 tiles of 64 columns over 48 threads (under 8 a thread,
        # uneven) pair at 32, and tiles of 64 over a team they do not deal out evenly keep their width.
        q = PL.builtin_plan(Problem("bf16", 8, 4096, 4096, epilogue="gated"), DOMAINS8, SCHEMA)
        for dtype, n, nr, m_blocks, threads, want in (
                ("bf16", 4096, 16, 1, 32, 64), ("s8", 4096, 32, 1, 48, 32), ("s8", 26624, 32, 1, 48, 64),
                ("s4", 4096, 16, 3, 48, 64), ("bf16", 4128, 32, 1, 32, 32), ("bf16", 4096, 64, 1, 32, 64),
                ("s8", 4096, 128, 1, 32, 128), ("bf16", 4112, 32, 1, 32, 0), ("f16", 4096, 32, 1, 32, 64),
                ("f32", 4096, 32, 1, 32, 64), ("bf16", 4096, 24, 1, 32, 0), ("s8", 14336, 32, 1, 48, 32),
                ("bf16", 4096, 64, 1, 48, 64)):
            p = Problem(dtype, 8, n, 4096, epilogue="gated", group=128 if dtype == "s4" else 0)
            r = dataclasses.replace(q, nr=nr, m_blocks=m_blocks, threads=threads)
            self.assertEqual(PL.paired_width(r, p), want, (dtype, n, nr, m_blocks, threads))
        self.assertEqual(PL.paired_width(q, Problem("bf16", 8, 4096, 4096)), 0)

    def test_paired_log_fields(self):
        # The line at the width the tiles pair at, when wider than the plan's; none for a store call.
        p = Problem("bf16", 8, 4096, 4096, epilogue="gated")
        for nr, widths in ((16, ["64"]), (32, ["64"]), (64, [])):
            r = PL.resolve(p, {"nr": nr}, DOMAINS8, SCHEMA)
            self.assertTrue(r.applied, nr)
            paired = PL.paired_log_fields(r.plan, p)
            self.assertEqual(sorted(paired), widths, nr)
            for w, fields in paired.items():
                self.assertEqual(fields, PL.plan_log_fields(PL.paired_plan(r.plan, p, int(w)), p))
                self.assertEqual(PL.compare_with_log(r.plan, p, dict(fields, pairing=w)), [])
        # The session looks a line up at its pairing=: one paired at another width than the tiles pair
        # at falls back to the plan as planned, and differs.
        q = PL.resolve(p, {"nr": 16}, DOMAINS8, SCHEMA).plan
        at32 = dict(PL.plan_log_fields(PL.paired_plan(q, p, 32), p), pairing="32")
        self.assertTrue(PL.compare_fields(PL.paired_log_fields(q, p).get("32", PL.plan_log_fields(q, p)), at32))
        store = Problem("bf16", 8, 4096, 4096)
        self.assertEqual(PL.paired_log_fields(PL.builtin_plan(store, DOMAINS8, SCHEMA), store), {})

    def test_a_gated_call_signs_its_paired_plan(self):
        # The built-in tiles of 32 columns and tiles of 16 both pair at 64 here: one plan runs, so the
        # search does not time nr=16 again. A store call, and a gated call that stages its rows, run
        # the plan as planned.
        def sig(p, **cfg):
            return PL.effective_signature(PL.resolve(p, cfg, DOMAINS8, SCHEMA).plan, p)

        gated = Problem("s8", 8, 24576, 4096, epilogue="gated")
        self.assertEqual(PL.paired_width(PL.builtin_plan(gated, DOMAINS8, SCHEMA), gated), 64)
        self.assertEqual(sig(gated, nr=16), sig(gated))
        self.assertNotEqual(sig(gated, mb=4), sig(gated))
        for p in (Problem("s8", 8, 24576, 4096), Problem("s8", 8, 4112, 4096, epilogue="gated")):
            self.assertNotEqual(sig(p, nr=16), sig(p), p.key())
        sp = C.Space(gated, SCHEMA, DOMAINS8)
        self.assertEqual([c.text for c in C.unique([sp.make({"nr": 16}), sp.make({"mb": 4})], sp)], ["mb=4"])


class TestLongStreams(unittest.TestCase):
    def test_long_streams_weigh_full_domains_for_a_shorter_pass(self):
        # As NativeCostModel.LongStreamsWeighFullDomainsForAShorterPass states it.
        hp = params()
        for t in (1, 2, 3, 5, 9, 13, 17, 25):
            b = plan(DOMAINS8, bf16(64, 151936, 2048, t))
            self.assertEqual((b.mb, b.kc), (hp["tile_rows"], 2048), t)
            self.assertLess(plan(DOMAINS8, bf16(64, 151936, 2048, t), "cost_model=0").kc, 2048, t)
            one = plan(DOMAINS8, bf16(96, 151936, 2048, t))
            self.assertEqual((one.mb, one.kc), (96, 2048), t)
        for t in (31, 32, 33, 35, 37):
            q = plan(DOMAINS32, bf16(33, 151936, 2048, t))
            if t == 32:
                self.assertEqual(q.mb, 33)
                self.assertLess(q.kc, 2048)
            else:
                self.assertEqual((q.mb, q.kc), (hp["tile_rows"], 2048), t)


class TestRulesGroups(unittest.TestCase):
    def test_even_teams_weigh_halves_that_divide_the_column_tiles(self):
        # As NativeCostModel.EvenTeamsWeighHalvesThatDivideTheColumnTiles states it.
        for m in (96, 128):
            p = Problem("f16", m, 4100, 4096, threads=32)
            q, r = plan(DOMAINS8, p), plan(DOMAINS8, p, "cost_model=0")
            self.assertNotEqual(q.col_groups, 16, m)
            self.assertEqual(q.col_groups, r.col_groups, m)

    def test_unpriced_routes_keep_groups_where_the_busiest_worker_holds(self):
        # As NativeCostModel.UnpricedRoutesKeepGroupsWhereTheBusiestWorkerHolds states it.
        def f32(m, n, k, t):
            return plan(DOMAINS8, Problem("f32", m, n, k, threads=t))

        s = f32(333, 4096, 14336, 25)
        self.assertEqual((s.col_groups, s.unit_tiles), (0, 0))
        g = f32(2047, 128256, 4096, 31)
        self.assertEqual(g.col_groups, 8)
        one = dataclasses.replace(g, col_groups=1)
        (aw, ar), (bw, br) = PL.partition_load(g, 2047, True, 4, 4), PL.partition_load(one, 2047, True, 4, 4)
        self.assertLess(aw, bw)
        self.assertLess(ar, br)
        self.assertEqual(f32(8192, 4096, 4096, 31).col_groups, 8)
        wide = plan(DOMAINS32, Problem("f32", 333, 8192, 28672, threads=33))
        self.assertEqual(wide.col_groups, 0)
        b = plan(DOMAINS8, Problem("s8", 2048, 8192, 28672, threads=17, int8_scheme="per_group"))
        self.assertGreater(b.unit_tiles, 0)
        self.assertEqual(b.domain_threads, 8)

    def test_groups_of_any_team_read_no_more_bytes_in_any_domain(self):
        # As NativeCostModel.GroupsOfAnyTeamReadNoMoreBytesInAnyDomain states it.
        for p in (bf16(64, 2048, 2048, 63), Problem("f16", 64, 6144, 4096, threads=63),
                  Problem("s8", 64, 4096, 4096, threads=63)):
            self.assertEqual(plan(DOMAINS32, p).col_groups, 0, p)
        self.assertEqual(plan(DOMAINS32, bf16(48, 1024, 1024, 31)).col_groups, 16)
        self.assertEqual(plan(DOMAINS8, Problem("f16", 100, 256, 4096, threads=7)).col_groups, 4)
        self.assertEqual(plan(DOMAINS8, Problem("s8", 192, 4128, 4096, threads=128)).col_groups, 0)
        # The bytes of each domain: the groups of 32 of the 63-thread BF16 call read the whole weight in both
        # domains for half the rows; the halves of 7 threads read what the slice reads.
        q = PL.rules_plan(bf16(64, 2048, 2048, 63), DOMAINS32, params(), SCHEMA)
        self.assertFalse(PL.groups_traffic_holds(q, 32, 0, 64, 2048, 2, 2.0, 32, DOMAINS32.l3_bytes))
        q = PL.rules_plan(Problem("f16", 100, 256, 4096, threads=7), DOMAINS8, params(), SCHEMA)
        self.assertTrue(PL.groups_traffic_holds(q, 4, 0, 100, 4096, 2, 2.0, 8, DOMAINS8.l3_bytes))

    def test_the_last_row_group_sweeps_its_rows_at_its_own_tiles(self):
        # As NativeCostModel.TheLastRowGroupSweepsItsRowsAtItsOwnTiles states it.
        for threads in (9, 17, 25):
            q = PL.Plan(nr=32, n_tiles=128, mb=192, m_blocks=104, row_unit=12, threads=threads)
            self.assertEqual(PL.groups_traffic_holds(q, 8, 0, 19968, 28672, 1, 1.0, 8, 32 << 20), threads == 25,
                             threads)
            self.assertEqual(plan(DOMAINS8, Problem("s8", 19968, 4096, 28672, threads=threads)).col_groups,
                             8 if threads == 25 else 0, threads)

    def test_uneven_row_groups_idle_behind_their_own_tiles(self):
        # As NativeCostModel.UnevenRowGroupsIdleBehindTheirOwnTiles states it.
        hp = params()
        p = bf16(180, 288, 4096, 15)
        q = plan(DOMAINS32, p, "cost_model=0,nr=32,mr=4,mb=12,kc=4096,row_unit=12,col_groups=8")
        self.assertEqual((q.col_groups, q.n_tiles, q.m_blocks), (8, 9, 15))
        one = bf16(12, 32, 4096, 1)
        r = plan(DOMAINS32, one, "cost_model=0,nr=32,mr=4,mb=12,kc=4096")
        c, c1 = CM.plan_cost(q, p, DOMAINS32, hp, SCHEMA), CM.plan_cost(r, one, DOMAINS32, hp, SCHEMA)
        tile_idle = c1.memory - c1.stream
        self.assertGreater(tile_idle, 0.0)
        self.assertAlmostEqual(c.memory - c.stream, 9 * tile_idle, delta=1e-9 * tile_idle)

    def test_partition_load_of_the_busiest_workers(self):
        # As NativeCostModel.PartitionLoadOfTheBusiestWorkers states it.
        q = PL.Plan(kind="f32", nr=32, mr=8, mb=48, m_blocks=7, n_tiles=1, threads=3, row_unit=12)
        self.assertEqual(PL.partition_load(q, 300, True, 4, 4), ((2 * 48 + 12) * 32, (2 * 48 + 12) * 4 + 32 * 4))
        q = dataclasses.replace(q, m_blocks=1, mb=96, n_tiles=4, col_groups=2)
        self.assertEqual(PL.partition_load(q, 96, True, 4, 4), (4 * 36 * 32, 36 * 4 + 4 * 32 * 4))
        self.assertEqual(PL.partition_load(dataclasses.replace(q, unit_tiles=1), 96, True, 4, 4), (-1, -1))


if __name__ == "__main__":
    unittest.main()
