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
"""The plan line: parsing, the plan signature and whether a candidate applied."""

import unittest

from grp_matmul_tuning import config as C
from grp_matmul_tuning import planlog as PL
from grp_matmul_tuning import space as SP
from grp_matmul_tuning.tests.helpers import line, problem

# The example of the task's statement, behind the logger's prefix.
EXAMPLE = ("[API    ][verbose][   1.234]: [GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN] api=routed fmt=s8 family=s8 act=silu "
           "phase=decode E=128 active=29 topk=8 tokens=8 rows=64 max_rows=7 threads=31 h=2816 i=704 units=62 n13=31 "
           "runs=29 sweep=0 chunk13=1408 chunk2=2816 order=own shared=1 share_chunks=4 source=env "
           "cfg=units=3,share_chunks=8")


class TestParse(unittest.TestCase):
    def test_a_line_with_or_without_the_logger_prefix(self):
        f = PL.parse_line(EXAMPLE)
        self.assertEqual(f["cfg"], "units=3,share_chunks=8")
        self.assertEqual((f["E"], f["units"], f["order"], f["source"]), ("128", "62", "own", "env"))
        self.assertEqual(PL.queue_key(f), "62,31,29,0,1408,2816,own,1,4")
        self.assertEqual(PL.parse_line(EXAMPLE[EXAMPLE.index("[GRP"):]), f)
        self.assertIsNone(PL.parse_line("RESULT name=x median_us=3"))
        text = "\n".join(["CONFIG name=x", EXAMPLE, "noise", line(units=10)])
        self.assertEqual([g["units"] for g in PL.plan_lines(text)], ["62", "10"])

    def test_call_of_a_line_reads_the_filters_fields(self):
        call = PL.call_of(PL.parse_line(EXAMPLE))
        self.assertEqual(call, C.Call(phase="decode", dtype="s8", api="routed", act="silu", e=128, active=29, topk=8,
                                      h=2816, i=704, tokens=8, max_rows=7, threads=31))

    def test_dropped_clause_warnings(self):
        text = ("[API    ][warning][1.0]: [GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] "
                "ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG: dropped clause 'phase=decode:l2_frac=0.5': "
                "l2_frac is a plan setting and takes no phase filter\n" + EXAMPLE)
        self.assertEqual(len(PL.dropped_clauses(text)), 1)
        self.assertTrue(PL.dropped_clauses(text)[0].startswith(C.ENV))


class TestSignature(unittest.TestCase):
    def test_queue_fields_in_call_order_then_the_extras(self):
        a, b = PL.parse_line(line(units=10, shared=0)), PL.parse_line(line(units=12, shared=0))
        sig = PL.signature([a, b], "cost_wei_mult=16", "on", "2")
        self.assertEqual(sig, "10,64,20,0,1024,1536,own,0,4;12,64,20,0,1024,1536,own,0,4|cost_wei_mult=16")
        self.assertNotEqual(sig, PL.signature([b, a], "cost_wei_mult=16", "on", "2"))
        self.assertEqual(PL.queue_part(sig), sig.split("|")[0])
        self.assertEqual(PL.signature([], "x", "on", "2"), "")
        self.assertEqual(len(PL.digest(sig)), 16)

    def test_heavy_light_counts_where_a_call_sweeps_and_share_min_steps_where_one_shares(self):
        decode = [PL.parse_line(line(sweep=0, shared=1))]
        prompt = [PL.parse_line(line(sweep=1, shared=0))]
        self.assertEqual(PL.signature(decode, "x", "off", "4"), PL.queue_key(decode[0]) + "|x|share_min_steps=4")
        self.assertEqual(PL.signature(prompt, "x", "off", "4"), PL.queue_key(prompt[0]) + "|x|heavy_light=off")
        self.assertEqual(PL.signature(decode, "x", "on", "2"), PL.signature(decode, "x", "off", "2"))
        self.assertNotEqual(PL.signature(decode, "x", "on", "2"), PL.signature(decode, "x", "on", "4"))

    def test_extras_hold_the_settings_the_line_does_not_show(self):
        p = problem(dtype="s8")
        static, hl, sms = SP.extras(p, {"cost_wei_mult": 32.0, "l2_frac": 0.65})
        self.assertEqual(static, "cost_wei_mult=32,l2_frac=0.65,subtile_rows=16,u8_src=auto,units=2")
        self.assertEqual((hl, sms), ("on", "2"))
        self.assertEqual(SP.extras(problem(dtype="bf16"), {})[0],
                         "cost_wei_mult=16,l2_frac=0.8,subtile_rows=16,units=2")
        self.assertEqual(SP.extras(p, {"prompt_units": 8}), SP.extras(p, {}))

    def test_unit_targets_with_queues_of_the_same_counts_are_not_twins(self):
        # bf16 SiLU, rows [4608, 0], H=4096, I=1280, one thread: prompt_units 5 and 6 both give 12 units,
        # 6 W13 units and 3 runs, but cut W2 differently.
        p = problem(dtype="bf16", phase="prompt", threads=1)
        self.assertNotEqual(SP.extras(p, {"prompt_units": 5}), SP.extras(p, {}))
        self.assertEqual(SP.extras(p, {"units": 3}), SP.extras(p, {}))


class TestVerdict(unittest.TestCase):
    def clauses(self, cfg, p=None):
        return C.parse_config(SP.env(p or problem(), cfg))[0]

    def test_applied_when_every_call_shows_its_settings(self):
        lines = [PL.parse_line(line(source="env", cfg="units=3,share_chunks=8"))] * 3
        self.assertEqual(PL.verdict(lines, self.clauses({"units": 3, "share_chunks": 8})), ("applied", ""))
        self.assertEqual(PL.verdict([PL.parse_line(line())], []), ("applied", ""))

    def test_dropped_mismatch_and_no_log(self):
        cl = self.clauses({"units": 3})
        st, why = PL.verdict([PL.parse_line(line())], cl)
        self.assertEqual(st, "dropped")
        self.assertIn("source=builtin", why)
        st, why = PL.verdict([PL.parse_line(line(source="env", cfg="units=4"))], cl)
        self.assertEqual(st, "mismatch")
        self.assertIn("the clauses give units=3", why)
        self.assertEqual(PL.verdict([], cl)[0], "no_log")
        self.assertEqual(PL.verdict([PL.parse_line(line(source="env", cfg="units=3"))], cl, ["dropped clause"]),
                         ("dropped", "dropped clause"))
        st, why = PL.verdict([PL.parse_line(line(source="env", cfg="units=5"))], [])
        self.assertEqual(st, "mismatch")

    def test_a_call_the_filters_do_not_select_keeps_the_built_in_settings(self):
        cl = self.clauses({"units": 3})
        lines = [PL.parse_line(line(source="env", cfg="units=3")), PL.parse_line(line(phase="prompt", max_rows=80))]
        self.assertEqual(PL.verdict(lines, cl)[0], "applied")
        other = [PL.parse_line(line(E=32))]
        self.assertEqual(PL.verdict(other, cl), ("dropped", "no call matched the clause's filters"))

    def test_plan_settings_alone_are_unverified(self):
        cl = self.clauses({"l2_frac": 0.65})
        self.assertEqual(PL.verdict([PL.parse_line(line())], cl)[0], "unverified")
        self.assertEqual(PL.verdict([PL.parse_line(line(source="env", cfg="units=3"))],
                                    self.clauses({"l2_frac": 0.65, "units": 3}))[0], "applied")

    def test_a_future_source_with_several_layers(self):
        cl = self.clauses({"units": 3})
        self.assertEqual(PL.verdict([PL.parse_line(line(source="file+env", cfg="units=3"))], cl)[0], "applied")


if __name__ == "__main__":
    unittest.main()
