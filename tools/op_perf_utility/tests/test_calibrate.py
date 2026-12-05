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
"""The cost model's inputs from the synthetic machine, worked by hand."""

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import EXAMPLE, example, example_doc  # noqa: E402

from op_perf_utility import cli  # noqa: E402
from op_perf_utility.matmul.calibrate import KEYS, calibrate, sweep_chains  # noqa: E402


class TestCalibrate(unittest.TestCase):
    def test_against_the_library_model(self):
        # Probe 1.2 prints the library's model: a path within 20% of it is priced right already;
        # s4 takes the int4 tile's path, f16 the widening loop's.  A latency off the model
        # (int8: 5 against 4) gives no cm_fma_lat, whose built-in 6 is a fitted floor: it goes
        # into the uarch value, with the memory terms in the library's form.
        doc = copy.deepcopy(example_doc())
        doc["uarch"]["dot"] = {p: {"ipc": 2.0, "latency": 6 if p == "bf16" else 4, "chains": 8}
                               for p in ("fp32", "bf16", "int8", "int4", "f16_widen")}
        doc["compute"]["int4"] = dict(doc["compute"]["int8"], instr_per_cycle=2.75, latency_cycles=4.0)
        doc["compute"]["f16_widen"] = dict(doc["compute"]["fp32"], instr_per_cycle=1.9)
        from op_perf_utility.common.ceilings import Ceilings

        cal = calibrate(Ceilings(doc, "model"))
        self.assertEqual(cal.paths, {"int4": {"cm_fma_pipes": 3}})
        self.assertEqual((cal.path_of("s4"), cal.path_of("u4"), cal.path_of("f16")), ("int4", "int4", "f16_widen"))
        self.assertEqual(cal.model["int8"], {"ipc": 2.0, "latency": 4})
        self.assertEqual(cal.measured["int4"], {"ipc": 2.75, "latency": 4.0})
        self.assertEqual(cal.plan_domain, 8)
        # mem_cycles: 256 cycles per KiB a thread with a domain's 8 threads streaming, times the square root of 8.
        self.assertEqual(cal.uarch_override(),
                         "fp32_ipc=2,fp32_lat=4,bf16_ipc=2,bf16_lat=6,int8_ipc=2,int8_lat=5,int4_ipc=2.75,"
                         "int4_lat=4,f16_widen_ipc=1.9,f16_widen_lat=4,mem_cycles=724,stream_cycles=128")
        self.assertEqual(set(cal.to_dict()), {"threads", "domain_threads", "common", "paths", "measured", "model"})
        self.assertEqual(sorted(k for k in cal.sources if "@" in k), ["cm_fma_pipes@int4"])
        self.assertIn("model 2", cal.sources["cm_fma_pipes@int4"])
        # Without DRAM in the ceilings the value holds the paths alone.
        doc["bandwidth"] = [b for b in doc["bandwidth"] if b["level"] != "dram"]
        self.assertNotIn("mem_cycles", calibrate(Ceilings(doc, "no dram")).uarch_override())

    def test_the_campaigns_model(self):
        # The model to compare with is the one the library prices the campaign with: a probe that
        # measured int8 at 4 a cycle where its own model says 4 gives no correction alone, but
        # does against a campaign that prices int8 at 2.
        doc = copy.deepcopy(example_doc())
        doc["uarch"]["dot"] = {"int8": {"ipc": 4.0, "latency": 4, "chains": 16}}
        doc["compute"]["int8"] = dict(doc["compute"]["int8"], instr_per_cycle=4.0)
        from op_perf_utility.common.ceilings import Ceilings

        c = Ceilings(doc, "four")
        self.assertNotIn("int8", calibrate(c).paths)
        self.assertEqual(calibrate(c, model={"int8": (2.0, 4)}).paths["int8"], {"cm_fma_pipes": 4})
        self.assertEqual(calibrate(c, model={}).paths["int8"], {"cm_fma_pipes": 4})

    def test_the_synthetic_machine(self):
        # 16 threads at 2.5 GHz (3.0 on one core), 8 to a domain.
        cal = calibrate(example())
        self.assertEqual((cal.threads, cal.domain_threads), (16, 8))
        self.assertEqual(cal.common, {
            "cm_l2_bytes": 32,         # 1280 GB/s / 16 threads / 2.5 GHz
            "cm_l3_cycles": 64,        # 1024 / (320 GB/s / 8 threads / 2.5 GHz)
            "cm_mem_cycles": 256,      # 1024 / (80 GB/s / 8 threads of one domain / 2.5 GHz)
            "cm_stream_cycles": 128,   # 1024 / (24 GB/s / 3.0 GHz)
        })
        # A probe without the library's model: every measured path gets its pipes, no path a
        # cm_fma_lat.
        self.assertEqual(cal.paths, {"fp32": {"cm_fma_pipes": 2}, "bf16": {"cm_fma_pipes": 2},
                                     "int8": {"cm_fma_pipes": 2}})
        self.assertEqual(cal.for_dtype("s4"), dict(cal.common, cm_fma_pipes=2))
        # No FP16 FMA measured: f16 weights take the FP32 path.
        self.assertEqual(cal.path_of("f16"), "fp32")
        self.assertEqual(sorted(cal.sources), sorted(
            ["cm_l2_bytes", "cm_l3_cycles", "cm_mem_cycles", "cm_stream_cycles"]
            + ["cm_fma_pipes@%s" % p for p in ("fp32", "bf16", "int8")]))

    def test_chains_of_the_sweep(self):
        # A path the probe swept gets the fewest chains at which one core reaches 95% of the
        # sweep's best rate; a path it did not sweep none (the library then takes
        # ceil(ipc x latency)).
        from op_perf_utility.common.ceilings import Ceilings

        doc = copy.deepcopy(example_doc())
        r = doc["compute"]["int8"]["instr_per_cycle"]
        doc["chain_sweep"] = {"chains": [4, 8, 12, 16, 24],
                              "instr_per_cycle": {"int8": [r / 4, r / 2, r * 0.75, r * 0.96, r],
                                                  "bf16": [r / 2, r, r, r, r]}}
        cal = calibrate(Ceilings(doc, "sweep"))
        items = cal.uarch_override().split(",")
        self.assertIn("int8_chains=16", items)
        self.assertIn("bf16_chains=8", items)
        self.assertFalse([i for i in items if i.startswith("fp32_chains=")])
        self.assertEqual((cal.measured["int8"]["chains"], "chains" in cal.measured["fp32"]), (16, False))
        self.assertIsNone(sweep_chains([]))
        self.assertEqual(sweep_chains([(4, r), (8, r * 0.96), (12, r)]), 4)
        self.assertEqual(sweep_chains([(4, r / 2), (8, r * 0.94), (12, r)]), 12)

    def test_team_and_domain(self):
        # 8 threads: L2 between the 1- and 16-thread points (648.5 GB/s), DRAM measured.
        cal = calibrate(example(), threads=8)
        self.assertEqual((cal.common["cm_l2_bytes"], cal.common["cm_mem_cycles"]), (32, 256))
        # A domain is at most the team.
        self.assertEqual(calibrate(example(), threads=4).domain_threads, 4)
        self.assertEqual(calibrate(example(), domain_threads=16).common["cm_l3_cycles"], 64)

    def test_the_memory_term_of_any_probe_team(self):
        # Probes of 8 and 16 threads on one machine measure its one-domain DRAM point alike (80 GB/s at 8
        # threads); the 16-thread one also its whole team (120 GB/s). Both give one memory term, the one a
        # tuning campaign of any team takes; a probe of 4 threads, which fills no domain, gives its 4 threads'
        # bandwidth over the domain's 8 and says so.
        from op_perf_utility.common.ceilings import Ceilings

        def probe(threads):
            doc = copy.deepcopy(example_doc())
            doc["run"] = dict(doc["run"], threads=threads, domain_threads=min(8, threads))
            doc["bandwidth"] = [b for b in doc["bandwidth"] if b["threads"] <= threads]
            if threads == 4:
                doc["bandwidth"] += [{"level": "dram", "threads": 4, "bytes_per_thread": 1 << 30, "gbps": 60.0}]
            return Ceilings(doc, "probe%d" % threads)

        cals = {t: calibrate(probe(t)) for t in (8, 16)}
        for t, cal in cals.items():
            self.assertEqual((cal.threads, cal.plan_domain, cal.common["cm_mem_cycles"]), (t, 8, 256), t)
            self.assertIn("mem_cycles=724,", cal.uarch_override())
            self.assertEqual(cal.sources["cm_mem_cycles"],
                             "DRAM 4.00 B/cycle per thread, one L3 domain's 8 threads streaming")
        # And for any team the campaign tunes.
        self.assertEqual({calibrate(probe(16), threads=t).common["cm_mem_cycles"] for t in (1, 7, 16, 32)}, {256})
        small = calibrate(probe(4))
        self.assertEqual(small.common["cm_mem_cycles"], 341)  # 1024 / (60 GB/s / 8 / 2.5 GHz)
        self.assertIn("taken as at the probe's 4 threads, which fill no domain", small.sources["cm_mem_cycles"])
        # Without an L3 domain from the topology the plan takes the family's, which the 4-thread probe's own
        # domain_threads (capped at its team) is not.
        doc = copy.deepcopy(probe(4).doc)
        doc["uarch"] = dict(doc["uarch"], l3_domain_cores=0, family_l3_cores=8)
        family = calibrate(Ceilings(doc, "family"))
        self.assertEqual((family.plan_domain, family.common["cm_mem_cycles"]), (8, 341))
        self.assertIn("mem_cycles=%d," % round(341 * 8 ** 0.5), family.uarch_override())

    def test_no_memory_term_from_a_domain_point_of_several_domains(self):
        # A cpuset of 4 cores in each of two L3 domains of 8: the probe's 8-thread point ran on both domains, so it
        # measures no one domain's streams, and the model gets no memory terms, saying why. A point of one domain,
        # or one that records no domains (a probe before 1.3), gives the term as before.
        from op_perf_utility.common.ceilings import Ceilings

        def probe(domains):
            doc = copy.deepcopy(example_doc())
            for b in doc["bandwidth"]:
                if domains is not None:
                    b["domains"] = 1 if b["threads"] == 1 else domains if b["threads"] == 8 else 2
            return Ceilings(doc, "probe")

        split = calibrate(probe(2))
        self.assertNotIn("cm_mem_cycles", split.common)
        self.assertEqual(split.common["cm_stream_cycles"], calibrate(probe(1)).common["cm_stream_cycles"])
        self.assertEqual(split.missing["cm_mem_cycles"],
                         "the probe's DRAM point at 8 threads ran on 8 cores of 2 L3 domains of 8 cores, more than one "
                         "of them in part (a cpuset without a whole domain): probe on a cpuset that holds one")
        self.assertNotIn("mem_cycles=", split.uarch_override())
        # A point whose domains the probe could not tell (unbound threads, no topology) gives none either.
        unbound = calibrate(probe(0))
        self.assertNotIn("cm_mem_cycles", unbound.common)
        self.assertIn("could not tell the L3 domains of its DRAM point at 8 threads", unbound.missing["cm_mem_cycles"])
        for domains in (1, None):
            cal = calibrate(probe(domains))
            self.assertEqual((cal.common["cm_mem_cycles"], cal.missing), (256, {}), domains)
            self.assertIn("mem_cycles=724,", cal.uarch_override())
        # A domain of 16 threads, as given, on machines of domains of 8 cores: its point fills two of them.
        self.assertEqual(calibrate(probe(1), domain_threads=16).missing, {})
        # Between a point of unknown domains (8 threads) and one of two (16), a domain of 12 threads: unknown.
        doc = copy.deepcopy(example_doc())
        for b in doc["bandwidth"]:
            b["domains"] = {1: 1, 8: 0, 16: 2}[b["threads"]]
        between = calibrate(Ceilings(doc, "between"), domain_threads=12)
        self.assertIn("could not tell the L3 domains of its DRAM point at 8 threads", between.missing["cm_mem_cycles"])

    def test_each_point_of_the_memory_term_on_its_own_cores(self):
        # The term is read from the DRAM point of a domain's threads, or the two around it, each checked against
        # the cores and domains its own threads ran on (probe 1.4 records both; domains of 8 cores).
        from op_perf_utility.common.ceilings import Ceilings

        def probe(threads, team_cores, points, domain_threads=8):
            # points: threads -> (GB/s, domains, cores or None for a probe that records no point's cores[, the
            # cores in each domain])
            doc = copy.deepcopy(example_doc())
            doc["run"] = dict(doc["run"], threads=threads, team_cores=team_cores, domain_threads=domain_threads)
            doc["bandwidth"] = [b for b in doc["bandwidth"] if b["level"] != "dram"] + [
                dict({"level": "dram", "threads": n, "bytes_per_thread": 1 << 26, "gbps": p[0], "domains": p[1]},
                     **({} if p[2] is None else {"cores": p[2]}), **({"cores_per_domain": p[3]} if p[3:] else {}))
                for n, p in sorted(points.items())]
            return Ceilings(doc, "probe%d" % threads)

        # A domain of 12 threads between points of 8 and 24 threads, each in the domains its cores fill: 100 GB/s.
        packed = calibrate(probe(24, 24, {1: (24.0, 1, 1), 8: (80.0, 1, 8), 24: (160.0, 3, 24)}), domain_threads=12)
        self.assertEqual((packed.common["cm_mem_cycles"], packed.missing), (307, {}))  # 1024 / (100 / 12 / 2.5)
        # Between a point of 8 threads spread over two domains and one of 16 that fills them: none.
        apart = calibrate(probe(16, 16, {1: (24.0, 1, 1), 8: (80.0, 2, 8), 16: (120.0, 2, 16)}), domain_threads=12)
        self.assertNotIn("cm_mem_cycles", apart.common)
        self.assertEqual(apart.missing["cm_mem_cycles"],
                         "the probe's DRAM point at 8 threads ran on 8 cores of 2 L3 domains of 8 cores, more than one "
                         "of them in part (a cpuset without a whole domain): probe on a cpuset that holds one")
        # A probe of domains of 12 threads: its 12-thread point on 7 and 5 cores of two domains fills neither, on 8
        # and 4 one of them; the term of a domain of 8 lies between that point and one thread's.
        twelve = {1: (24.0, 1, 1, [1]), 12: (100.0, 2, 12, [7, 5]), 16: (120.0, 2, 16, [8, 8])}
        neither = calibrate(probe(16, 16, twelve, domain_threads=12))
        self.assertEqual(neither.missing["cm_mem_cycles"],
                         "the probe's DRAM point at 12 threads ran on 7 + 5 cores of 2 L3 domains of 8 cores, more "
                         "than one of them in part (a cpuset without a whole domain): probe on a cpuset that holds one")
        twelve[12] = (100.0, 2, 12, [8, 4])
        one = calibrate(probe(16, 16, twelve, domain_threads=12))
        self.assertEqual((one.common["cm_mem_cycles"], one.missing), (283, {}))  # 1024 / ((24 + 76 x 7 / 11) / 8 / 2.5)
        # 32 threads on 16 cores, a CPU of each core first: the 16-thread point fills two domains with 16 cores,
        # where the team's two threads a core would say 8. Its 16 threads on the siblings of 8 cores in two
        # domains, though, ran apart.
        first = calibrate(probe(32, 16, {1: (24.0, 1, 1), 16: (140.0, 2, 16), 32: (150.0, 2, 16)}), domain_threads=16)
        self.assertEqual((first.common["cm_mem_cycles"], first.missing), (293, {}))  # 1024 / (140 / 16 / 2.5)
        self.assertEqual(first.sources["cm_mem_cycles"],
                         "DRAM 3.50 B/cycle per thread, one L3 domain's 16 threads streaming")
        siblings = calibrate(probe(32, 16, {1: (24.0, 1, 1), 16: (90.0, 2, 8), 32: (150.0, 2, 16)}), domain_threads=16)
        self.assertIn("at 16 threads ran on 8 cores of 2 L3 domains of 8 cores", siblings.missing["cm_mem_cycles"])
        # 8 threads on the siblings of 4 cores of a domain: their bandwidth, noted; a probe that records no point's
        # cores takes the team's two threads a core and notes nothing.
        shared = calibrate(probe(16, 8, {1: (24.0, 1, 1), 8: (60.0, 1, 4), 16: (100.0, 1, 8)}))
        self.assertEqual(shared.common["cm_mem_cycles"], 341)  # 1024 / (60 / 8 / 2.5)
        self.assertEqual(shared.sources["cm_mem_cycles"], "DRAM 3.00 B/cycle per thread, one L3 domain's 8 threads "
                         "streaming (taken as at 8 threads sharing 4 cores)")
        older = calibrate(probe(16, 8, {1: (24.0, 1, None), 8: (60.0, 1, None), 16: (100.0, 1, None)}))
        self.assertEqual((older.common["cm_mem_cycles"], older.sources["cm_mem_cycles"]),
                         (341, "DRAM 3.00 B/cycle per thread, one L3 domain's 8 threads streaming"))
        # Without an L3 domain from the topology a domain has the family's 8 cores, not the 4 the 8 domain threads
        # of that team take: a point of 8 cores on two domains ran apart.
        doc = probe(16, 8, {1: (24.0, 1, 1), 8: (80.0, 2, 8), 16: (100.0, 2, 8)}).doc
        doc["uarch"] = dict(doc["uarch"], l3_domain_cores=0, family_l3_cores=8)
        family = calibrate(Ceilings(doc, "family"))
        self.assertEqual(family.plan_domain, 8)
        self.assertIn("at 8 threads ran on 8 cores of 2 L3 domains of 8 cores", family.missing["cm_mem_cycles"])

    def test_ranges_and_paths(self):
        doc = copy.deepcopy(example_doc())
        doc["compute"]["fp16"] = dict(doc["compute"]["fp32"], flops_per_instr=64, instr_per_cycle=0.4,
                                      latency_cycles=200.0)
        doc["compute"]["int4"] = dict(doc["compute"]["int8"], instr_per_cycle=0.001)
        cal = calibrate(example(compute=doc["compute"]))
        # Rounded into the keys' ranges, and the uarch value into the ranges the library takes.
        self.assertEqual(cal.paths["fp16"], {"cm_fma_pipes": 1})
        self.assertEqual(cal.path_of("f16"), "fp16")
        self.assertEqual(cal.settings("int8"),
                         "cm_fma_pipes=2,cm_l2_bytes=32,cm_l3_cycles=64,cm_mem_cycles=256,cm_stream_cycles=128")
        items = cal.uarch_override().split(",")
        self.assertIn("fp16_ipc=0.4", items)
        self.assertIn("fp16_lat=64", items)
        self.assertIn("int4_ipc=0.01", items)
        cal.common["cm_mem_cycles"] = 1 << 20
        self.assertIn("mem_cycles=1048576", cal.uarch_override().split(","))
        self.assertEqual([c.split(":")[0] for c in cal.override().split(";")],
                         ["dtype=bf16", "dtype=s8", "dtype=s4", "dtype=f16"])

    def test_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["calibrate", "--ceilings", EXAMPLE, "--format", "json"]), 0)
        rows = json.loads(out.getvalue())
        self.assertEqual({r["key"] for r in rows}, set(KEYS))
        self.assertIn({"key": "cm_l2_bytes", "path": "all", "value": 32, "builtin": 16,
                       "source": "L2 32.0 B/cycle per thread at 16 threads"}, rows)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "o.txt")
            self.assertEqual(cli.main(["calibrate", "--ceilings", EXAMPLE, "--format", "settings", "-o", path]), 0)
            with open(path) as f:
                self.assertTrue(f.read().startswith("dtype=bf16:cm_fma_pipes=2,cm_l2_bytes=32,"))
            self.assertEqual(cli.main(["calibrate", "--ceilings", EXAMPLE, "--format", "uarch", "-o", path]), 0)
            with open(path) as f:
                self.assertEqual(f.read().strip(), "fp32_ipc=2,fp32_lat=4,bf16_ipc=2,bf16_lat=6,int8_ipc=2,int8_lat=5,"
                                 "mem_cycles=724,stream_cycles=128")


if __name__ == "__main__":
    unittest.main()
