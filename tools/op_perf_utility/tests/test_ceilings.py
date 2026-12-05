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
"""The ceilings document: validation, lookups, machine matching and output."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import EXAMPLE, example, example_doc  # noqa: E402

from op_perf_utility import cli  # noqa: E402
from op_perf_utility.common import report  # noqa: E402
from op_perf_utility.common.ceilings import Ceilings, CeilingsError, validate  # noqa: E402


class ValidateTest(unittest.TestCase):
    def test_example_is_valid(self):
        self.assertEqual(validate(example_doc()), [])

    def test_errors(self):
        doc = example_doc()
        doc["format"] = "other"
        doc["compute"]["avx"] = {"flops_per_instr": 1}
        doc["bandwidth"].append({"level": "l4", "threads": 1, "gbps": 1.0})
        doc["clock"] = {"ghz_1core": 0}
        errs = validate(doc)
        self.assertTrue(any("format" in e for e in errs))
        self.assertTrue(any("unknown path 'avx'" in e for e in errs))
        self.assertTrue(any("level must be one of" in e for e in errs))
        self.assertTrue(any("clock" in e for e in errs))
        with self.assertRaises(CeilingsError):
            Ceilings(doc)

    def test_probe_1_1_fields(self):
        doc = example_doc()
        doc["write_bandwidth"] = [{"level": "dram", "threads": 0, "gbps": 1.0}]
        doc["run"]["team_cores"] = -1
        errs = validate(doc)
        self.assertTrue(any("write_bandwidth[0]" in e for e in errs))
        self.assertTrue(any("team_cores" in e for e in errs))

    def test_probe_1_2_fields(self):
        doc = example_doc()
        doc["uarch"]["dot"] = {"int8": {"ipc": 0, "latency": 4}}
        doc["chain_sweep"] = {"chains": [4, 8], "instr_per_cycle": {"int8": [1.0]}}
        errs = validate(doc)
        self.assertTrue(any("uarch.dot" in e for e in errs))
        self.assertTrue(any("chain_sweep" in e for e in errs))
        doc["uarch"]["dot"] = {"int8": {"ipc": 3.5, "latency": 4, "chains": 14}}
        doc["chain_sweep"]["instr_per_cycle"] = {"int8": [1.0, 2.0], "bf16": [0.67, 1.33]}
        c = Ceilings(doc, "1.2")
        self.assertEqual(c.model, {"int8": (3.5, 4)})
        self.assertEqual(c.chain_rates("int8"), [(4, 1.0), (8, 2.0)])
        self.assertEqual(c.chain_rates("fp32"), [])
        self.assertEqual(example().model, {})
        text = c.summary()
        self.assertIn("(library model 3.5 / 4)", text)
        self.assertIn("chains  bf16: 4: 0.67, 8: 1.33", text)
        # A model whose memory terms are not measured prices at 2 a cycle.
        doc["uarch"].update({"mem_cycles": 0, "stream_cycles": 0, "priced": False})
        self.assertEqual(Ceilings(doc, "1.2").model, {"int8": (2.0, 4)})

    def test_load_missing_file(self):
        with self.assertRaises(CeilingsError):
            Ceilings.load(os.path.join(tempfile.gettempdir(), "no_such_ceilings.json"))


class LookupTest(unittest.TestCase):
    def setUp(self):
        self.c = example()

    def test_machine(self):
        c = self.c
        self.assertEqual(c.threads, 16)
        self.assertEqual(c.domain_threads, 8)
        self.assertEqual(c.clock_ghz(1), 3.0)
        self.assertEqual(c.clock_ghz(4), 2.5)
        self.assertEqual(c.team_l2_bytes(4), 4 << 20)
        self.assertEqual(c.team_l3_bytes(8), 32 << 20)
        self.assertEqual(c.team_l3_bytes(9), 64 << 20)

    def test_domain_falls_back_to_cpu(self):
        run = dict(example_doc()["run"])
        del run["domain_threads"]
        uarch = dict(example_doc()["uarch"], l3_domain_cores=0)
        self.assertEqual(example(run=run, uarch=uarch).domain_threads, 8)

    def test_domain_cores_of_the_family(self):
        # Without an L3 domain from the topology a domain has the family's cores, which the plan takes, before the
        # cores of the run's domain threads (8 threads of a team of 16 on 8 cores: 4).
        run = dict(example_doc()["run"], team_cores=8)
        uarch = dict(example_doc()["uarch"], l3_domain_cores=0)
        self.assertEqual(example(run=run, uarch=uarch).domain_cores, 8)
        self.assertEqual(example(run=run, uarch=dict(uarch, family_l3_cores=0)).domain_cores, 4)
        self.assertEqual(example(run=run).domain_cores, 8)

    def test_compute(self):
        c = self.c
        self.assertEqual(c.compute_gflops("bf16", 16), 5120.0)
        self.assertEqual(c.compute_gflops("bf16", 4), 1280.0)
        self.assertFalse(c.has_compute("fp16"))
        with self.assertRaises(CeilingsError):
            c.compute_gflops("fp16", 16)
        self.assertEqual(c.instr_per_cycle("int8"), 2.0)
        self.assertEqual(c.latency_cycles("bf16"), 6.0)
        self.assertIsNone(c.latency_cycles("fp16"))

    def test_bandwidth(self):
        c = self.c
        self.assertEqual(c.bandwidth_gbps("dram", 8), 80.0)
        self.assertAlmostEqual(c.bandwidth_gbps("dram", 4), 24.0 + (80.0 - 24.0) * 3 / 7)
        self.assertEqual(c.bandwidth_gbps("dram", 32), 120.0)  # saturated
        self.assertEqual(c.bandwidth_gbps("l2", 32), 2560.0)  # private: per thread
        self.assertEqual(c.bandwidth_gbps("l3", 32), 1280.0)  # per core: twice the cores
        with self.assertRaises(CeilingsError):
            example(bandwidth=[{"level": "l1", "threads": 1, "gbps": 1.0}]).bandwidth_gbps("dram", 1)

    def test_bandwidth_above_a_team_of_part_of_a_domain(self):
        # A probe of 4 threads on L3 domains of 8 cores: L1, L2 and L3 scale per core, a team that ends inside a
        # domain taking that domain's cores alone; DRAM stays at its last point. Each level is extrapolated above
        # its last point.
        run = dict(example_doc()["run"], threads=4, domain_threads=4)
        c = example(run=run, bandwidth=[{"level": "l1", "threads": 4, "gbps": 640.0},
                                        {"level": "l2", "threads": 4, "gbps": 320.0},
                                        {"level": "l3", "threads": 1, "gbps": 60.0},
                                        {"level": "l3", "threads": 4, "gbps": 200.0},
                                        {"level": "dram", "threads": 4, "gbps": 60.0}])
        self.assertEqual([c.bandwidth_gbps("l3", t) for t in (4, 6, 8, 9, 16, 24)],
                         [200.0, 300.0, 400.0, 450.0, 800.0, 1200.0])
        self.assertEqual(c.bandwidth_gbps("l3", 9) / c.bandwidth_gbps("l3", 8), 1.125)
        self.assertEqual((c.bandwidth_gbps("l2", 16), c.bandwidth_gbps("l1", 8), c.bandwidth_gbps("dram", 16)),
                         (1280.0, 1280.0, 60.0))
        self.assertEqual([c.extrapolated("l3", t) for t in (1, 4, 5)], [False, False, True])
        # Probes of 8, 12 and 16 threads of the same per-core L3 bandwidth (two, one and a half, and one domain
        # below the teams) give each team what the probe of 4 does, extrapolated or measured between points: the
        # bound does not depend on the probe's team.
        for n in (8, 12, 16):
            cn = example(run=dict(example_doc()["run"], threads=n, domain_threads=8),
                         bandwidth=[{"level": "l3", "threads": n, "gbps": 50.0 * n}])
            self.assertEqual([cn.bandwidth_gbps("l3", t) for t in (9, 12, 16, 24)],
                             [c.bandwidth_gbps("l3", t) for t in (9, 12, 16, 24)], n)
        self.assertEqual(self.c.bandwidth_gbps("l3", 24), 640.0 * 3 / 2)

    def test_rates(self):
        c = self.c
        self.assertAlmostEqual(c.bytes_per_cycle_per_thread("l2", 16), 1280.0 / 16 / 2.5)
        self.assertAlmostEqual(c.cycles_per_kib_per_thread("dram", 1), 1024.0 / (24.0 / 3.0))

    def test_write_bandwidth(self):
        # Without write points the stores have no bandwidth of their own.
        self.assertFalse(self.c.has_level("dram", write=True))
        c = example(write_bandwidth=[{"level": "dram", "threads": 1, "gbps": 12.0},
                                     {"level": "dram", "threads": 16, "gbps": 60.0}])
        self.assertTrue(c.has_level("dram", write=True))
        self.assertAlmostEqual(c.bandwidth_gbps("dram", 4, write=True), 12.0 + 48.0 * 3 / 15)
        self.assertEqual(c.bandwidth_gbps("dram", 32, write=True), 60.0)
        self.assertEqual(c.measured_threads("dram", write=True), 16)
        self.assertEqual(c.bandwidth_gbps("dram", 16), 120.0)  # reads unchanged
        with self.assertRaises(CeilingsError):
            c.bandwidth_gbps("l2", 1, write=True)

    def test_team_domains(self):
        # Probe 1.3 records the L3 domains of the team's CPUs; an older file, none.
        c = example(run=dict(example_doc()["run"], team_domains=2))
        self.assertEqual((c.team_domains, self.c.team_domains), (2, 0))
        self.assertIn("in 2 L3 domains", c.summary())
        self.assertNotIn("L3 domains", self.c.summary().splitlines()[0])
        with self.assertRaises(CeilingsError):
            example(run=dict(example_doc()["run"], team_domains=-1))
        # And each bandwidth point's domains (probe 1.3) and cores (probe 1.4), next to the points a bandwidth is
        # taken from: that count's, else the two around it, else the nearest.
        bw = [dict(b, domains={1: 1, 8: 2, 16: 3}[b["threads"]], cores={1: 1, 8: 4, 16: 0}[b["threads"]],
                   cores_per_domain={1: [1], 8: [3, 1], 16: []}[b["threads"]]) for b in example_doc()["bandwidth"]]
        c = example(bandwidth=bw)
        self.assertEqual([c.read_points("dram", t) for t in (1, 4, 8, 12, 16, 32)],
                         [[1], [1, 8], [8], [8, 16], [16], [16]])
        self.assertEqual(c.read_points("dram", 4, write=True), [])
        self.assertEqual([(c.point_domains("dram", t), c.point_cores("dram", t), c.point_cores_per_domain("dram", t))
                          for t in (1, 8, 16)], [(1, 1, [1]), (2, 4, [3, 1]), (3, 0, [])])
        # None, 0 and empty where a point records none of them (a file before 1.3, or no write points).
        self.assertEqual((self.c.point_domains("dram", 8), self.c.point_cores("dram", 8),
                          self.c.point_cores_per_domain("dram", 8), c.point_domains("dram", 8, write=True),
                          c.point_cores("dram", 8, write=True)), (None, 0, [], None, 0))
        for k, v in (("domains", -1), ("domains", "2"), ("cores", -1), ("cores", "2"), ("cores_per_domain", 4),
                     ("cores_per_domain", [4, 0]), ("cores_per_domain", ["4"])):
            with self.assertRaises(CeilingsError, msg=(k, v)):
                example(bandwidth=[dict(example_doc()["bandwidth"][0], **{k: v})])

    def test_smt_team(self):
        # 16 threads on 8 cores: two siblings a core share its pipes, L1 and L2.
        run = dict(example_doc()["run"], team_cores=8)
        c = example(run=run)
        self.assertEqual((c.team_cores, c.cores(16), c.cores(4), c.cores(3)), (8, 8, 2, 2))
        self.assertEqual(c.team_l2_bytes(16), 8 << 20)
        self.assertEqual(c.compute_gflops("bf16", 16), 5120.0)
        self.assertEqual(c.compute_gflops("bf16", 4), 5120.0 / 8 * 2)
        self.assertEqual(c.bandwidth_gbps("l2", 32), 2560.0)  # 16 cores against the probe's 8
        self.assertIn("on 8 cores", c.summary())
        self.assertEqual(self.c.cores(4), 4)  # without team_cores, a thread a core


class MatchTest(unittest.TestCase):
    def test_match(self):
        c = example()
        hw = {"vendor": "ExampleVendor", "family": 1, "model": 1, "l3_kib": 32768, "l3_domain_threads": 8,
              "isa": ["avx512f", "avx512bf16", "avx512vnni"], "logical_cpus": 999}
        self.assertEqual(c.match(hw), [])
        bad = c.match(dict(hw, model=2, isa=["avx512f"]))
        self.assertEqual(len(bad), 2)
        self.assertTrue(bad[0].startswith("model:"))
        self.assertTrue(bad[1].startswith("isa:"))
        # A field one side does not report is not compared.
        self.assertEqual(c.match(dict(hw, l2_kib=0, stepping=7)), [])
        # AVX512-FP16, which a probe or schema before 1.2 does not list, has its own flag.
        self.assertEqual(c.match(dict(hw, isa=hw["isa"] + ["avx512fp16"])), [])

    def test_brief_holds_no_measurement(self):
        b = example().brief()
        self.assertEqual(set(b), {"probe_version", "created", "threads"})


class OutputTest(unittest.TestCase):
    def test_summary(self):
        s = example().summary()
        self.assertIn("compute bf16", s)
        self.assertIn("bandwidth dram", s)

    def test_render(self):
        rows = [{"a": 1, "b": 0.123456}, {"a": 22, "b": None}]
        t = report.render(rows)
        self.assertIn("0.1235", t)
        self.assertEqual(report.render(rows, "csv").splitlines(), ["a,b", "1,0.123456", "22,"])
        self.assertEqual(json.loads(report.render(rows, "json"))[1]["a"], 22)
        with self.assertRaises(ValueError):
            report.render(rows, "xml")

    def test_cli_show(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["show", EXAMPLE]), 0)
        self.assertIn("ExampleVendor", out.getvalue())


if __name__ == "__main__":
    unittest.main()
