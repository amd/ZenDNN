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
"""collect: the driver's RESULT, CHECK and ERROR lines and the records of a session's outputs."""

import os
import shlex
import unittest

from grp_matmul_tuning import session as SE
from grp_matmul_tuning.backends import synthetic
from grp_matmul_tuning.tests.helpers import REPLAY, SYNTH_ENV, TempDirCase, problem

P = problem(phase="decode")
Q = problem(phase="prompt", tokens=512)
PARAMS = {"repeats": 2, "layers": 1, "iters": 5, "warmup": 1, "seed": 1, "dedup": True}


class TestOutput(unittest.TestCase):
    def test_the_driver_s_lines(self):
        text = "\n".join([
            "CONFIG name=s.t0001 algo=4 config=- threads=32 dtype=s8 E=64",
            "[API    ][verbose][1.0]: something else",
            "RESULT name=s.t0001 passes=30 median_us=812.5 mean_us=815.0 min_us=800.1 p90_us=830.0 mad_us=4.25",
            "CHECK name=s.t0001 hash=0123456789abcdef",
            "ERROR name=s.t0002 status=-21 what=isa_unsupported: f16 experts need AVX512-FP16",
            "ERROR name=s.t0004 status=-100 what=no%20usable%20routing%20line",
            "[API    ][info   ][0.013253]:[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] machine: l1d=32K l2=1024K",
            "noise RESULT name=s.t0003 passes=1 median_us=5",
        ])
        out = SE.parse_output(text)
        self.assertEqual(out["RESULT"]["s.t0001"]["median_us"], "812.5")
        self.assertEqual(out["RESULT"]["s.t0001"]["mad_us"], "4.25")
        self.assertEqual(out["CHECK"]["s.t0001"]["hash"], "0123456789abcdef")
        self.assertEqual(out["ERROR"]["s.t0002"], {"name": "s.t0002", "status": "-21",
                                                   "what": "isa_unsupported: f16 experts need AVX512-FP16"})
        self.assertEqual(out["CONFIG"]["s.t0001"]["algo"], "4")
        self.assertIn("s.t0003", out["RESULT"])
        self.assertEqual(out["ERROR"]["s.t0004"]["what"], "no usable routing line")
        self.assertEqual(SE.machine_line(text), "l1d=32K l2=1024K")


class TestCollect(TempDirCase):
    def session(self, cands, probs=(P, Q), env=None, name="s", run=True, **params):
        sdir = self.path(name)
        man = SE.build_manifest(name, "search", 1, list(probs), cands, shlex.split(REPLAY), dict(PARAMS, **params))
        SE.write_session(sdir, man)
        if run:
            synthetic.run_session(sdir, dict(SYNTH_ENV, **(env or {})))
        return sdir

    @staticmethod
    def by_kind(recs, kind):
        return [r for r in recs if r["kind"] == kind]

    def probes(self, recs):
        return {(r["pid"], r["text"]): r for r in self.by_kind(recs, "probe")}

    def test_records_of_a_session(self):
        sdir = self.session({P.pid: [{"units": 3}, {"unit_order": "own"}], Q.pid: [{"prompt_units": 8}]})
        recs = SE.collect(sdir)
        probes = self.probes(recs)
        self.assertEqual(len(probes), 5)
        self.assertEqual({r["status"] for r in probes.values()}, {"applied"})
        self.assertEqual(probes[(P.pid, "")]["calls"], 8)
        self.assertEqual(len(probes[(P.pid, "units=3")]["hash"]), 16)
        self.assertEqual(probes[(P.pid, "units=3")]["api"], ["routed"])
        same = self.by_kind(recs, "same")
        self.assertEqual([(r["pid"], r["text"], r["same_as"]) for r in same], [(P.pid, "unit_order=own", "")])
        timed = self.by_kind(recs, "timed")
        # Per repeat: P's built-in, units=3 and built-in again (its twin is not timed), Q's three runs.
        self.assertEqual(len(timed), 2 * (3 + 3))
        t = timed[0]
        for k in ("pid", "config", "text", "repeat", "median_us", "mad_us", "hash", "probe_status", "sig", "session"):
            self.assertIn(k, t)
        self.assertTrue(all(r["status"] == "ok" and r["median_us"] > 0 and r["passes"] == 5 for r in timed))
        self.assertEqual({r["config"].get("units") for r in timed if r["pid"] == P.pid}, {None, 3})

    def test_plan_settings_are_unverified_unless_the_plan_line_moves(self):
        recs = SE.collect(self.session({P.pid: [{"l2_frac": 0.65}], Q.pid: [{"l2_frac": 0.65}]}))
        probes = self.probes(recs)
        self.assertEqual(probes[(P.pid, "l2_frac=0.65")]["status"], "unverified")
        self.assertEqual(probes[(Q.pid, "l2_frac=0.65")]["status"], "applied")
        self.assertIn("differ from the built-in", probes[(Q.pid, "l2_frac=0.65")]["reason"])

    def test_a_setting_the_library_ignores_is_dropped_or_a_mismatch(self):
        sdir = self.session({P.pid: [{"units": 3}, {"units": 3, "share_chunks": 8}], Q.pid: []},
                            env={"GMT_SYNTH_IGNORE": "units"}, probs=(P,))
        probes = self.probes(SE.collect(sdir))
        self.assertEqual(probes[(P.pid, "units=3")]["status"], "dropped")
        self.assertEqual(probes[(P.pid, "units=3,share_chunks=8")]["status"], "mismatch")

    def test_changed_output_bits_and_failed_runs(self):
        sdir = self.session({P.pid: [{"units": 3}, {"units": 4}, {"units": 6}]}, probs=(P,),
                            env={"GMT_SYNTH_BITS": "units=4", "GMT_SYNTH_FAIL": "units=6"})
        os.remove(os.path.join(sdir, "out", "t0002.txt"))
        recs = SE.collect(sdir)
        probes = self.probes(recs)
        self.assertEqual(probes[(P.pid, "units=3")]["status"], "applied")
        self.assertEqual(probes[(P.pid, "units=4")]["status"], "bits_changed")
        self.assertEqual(probes[(P.pid, "units=6")]["status"], "failed")
        self.assertIn("ERROR status=-1", probes[(P.pid, "units=6")]["reason"])
        timed = {r["run"]: r for r in self.by_kind(recs, "timed")}
        self.assertEqual(timed["t0002"]["status"], "failed")
        self.assertIn("no output", timed["t0002"]["reason"])
        self.assertTrue(all(r["status"] == "failed" for r in timed.values() if r["text"] == "units=6"))
        self.assertTrue(all(r["status"] == "ok" for r in timed.values() if r["text"] == "units=4"))

    def test_a_result_of_another_run_or_an_unsupported_dtype_fails(self):
        sdir = self.session({P.pid: [{"units": 3}]}, probs=(P,))
        path = os.path.join(sdir, "out", "t0001.txt")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace("name=s.t0001", "name=s.t0009"))
        timed = {r["run"]: r for r in self.by_kind(SE.collect(sdir), "timed")}
        self.assertIn("no RESULT line for s.t0001 (found s.t0009)", timed["t0001"]["reason"])
        f16 = problem(dtype="f16")
        recs = SE.collect(self.session({f16.pid: [{"units": 3}]}, probs=(f16,), name="f16"))
        self.assertTrue(all(r["status"] == "failed" for r in recs if r["kind"] in ("probe", "timed")))
        self.assertIn("isa_unsupported", recs[0]["reason"])

    def test_an_unfinished_session(self):
        sdir = self.session({P.pid: [{"units": 3}]}, probs=(P,), run=False)
        with self.assertRaises(RuntimeError):
            SE.collect(sdir)
        self.assertEqual([r["status"] for r in SE.collect(sdir, partial=True) if r["kind"] == "probe"],
                         ["failed", "failed"])
        self.assertEqual([r for r in SE.collect(sdir, partial=True) if r["kind"] == "timed"], [])


if __name__ == "__main__":
    unittest.main()
