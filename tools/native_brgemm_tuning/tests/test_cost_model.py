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


if __name__ == "__main__":
    unittest.main()
