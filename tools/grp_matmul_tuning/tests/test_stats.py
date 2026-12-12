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
"""Statistics: per-session ratios, noise, significance, geomeans, twins and exclusions."""

import math
import os
import unittest

from grp_matmul_tuning import results as R
from grp_matmul_tuning.tests.helpers import TempDirCase


def timed(pid, sid, text, us, stage="search"):
    return {"kind": "timed", "stage": stage, "session": sid, "pid": pid, "text": text, "status": "ok",
            "median_us": us}


def probe(pid, sid, text, status="applied", sig="s", stage="search"):
    return {"kind": "probe", "stage": stage, "session": sid, "pid": pid, "text": text, "status": status,
            "reason": "why" if status not in ("applied", "unverified") else "", "sig": sig}


def session(pid, sid, builtin, cands):
    """Records of one session: the built-in runs and each candidate's (text -> times)."""
    out = [probe(pid, sid, "")] + [timed(pid, sid, "", t) for t in builtin]
    for text, ts in cands.items():
        out.append(probe(pid, sid, text))
        out += [timed(pid, sid, text, t) for t in ts]
    return out


class TestStat(unittest.TestCase):
    def test_median_and_relative_mad(self):
        s = R.Stat([10.0, 11.0, 9.0, 10.0, 30.0])
        self.assertEqual((s.n, s.median), (5, 10.0))
        self.assertAlmostEqual(s.rel_mad, 1.4826 * 0.1)
        self.assertEqual(R.Stat([5.0]).rel_mad, 0.0)
        self.assertTrue(math.isnan(R.median([])))
        self.assertEqual(R.median([1.0, 2.0, 3.0, 4.0]), 2.5)

    def test_geomean_with_weights(self):
        self.assertAlmostEqual(R.geomean([0.9, 1.0 / 0.9]), 1.0)
        self.assertAlmostEqual(R.geomean([0.5, 1.0], [3.0, 1.0]), 0.5 ** 0.75)

    def test_significance_needs_a_gain_beyond_noise_and_min_gain_in_every_session(self):
        cs = R.CandStat("units=3")
        cs.add("a", 0.95, 0.01)
        self.assertTrue(cs.significant(0.02))
        self.assertFalse(cs.significant(0.06))
        cs.add("b", 0.97, 0.04)
        self.assertFalse(cs.significant(0.02))
        self.assertAlmostEqual(cs.ratio, math.sqrt(0.95 * 0.97))
        self.assertEqual(cs.noise, 0.04)
        slow = R.CandStat("x")
        slow.add("a", 1.05, 0.02)
        self.assertTrue(slow.regresses(0.02))
        self.assertFalse(slow.regresses(0.06))


class TestSummarize(unittest.TestCase):
    def test_ratio_and_noise_per_session(self):
        recs = session("p", "s1", [100.0, 102.0, 98.0, 100.0], {"units=3": [90.0, 91.0, 89.0]})
        ps = R.summarize(recs)["p"]
        cs = ps.cands["units=3"]
        self.assertAlmostEqual(cs.ratios[0], 0.9)
        b, c = R.Stat([100.0, 102.0, 98.0, 100.0]), R.Stat([90.0, 91.0, 89.0])
        self.assertAlmostEqual(cs.noises[0], 2.0 * math.sqrt(b.rel_mad ** 2 + c.rel_mad ** 2))
        self.assertTrue(cs.significant(0.02))
        self.assertEqual((ps.builtin_us, ps.sessions), (100.0, 1))
        recs += session("p", "s2", [100.0] * 4, {"units=3": [98.5] * 3})
        cs = R.summarize(recs)["p"].cands["units=3"]
        self.assertEqual(cs.sessions, ["s1", "s2"])
        self.assertFalse(cs.significant(0.02))
        self.assertAlmostEqual(cs.ratio, math.sqrt(0.9 * 0.985))

    def test_stages_are_apart(self):
        recs = session("p", "s1", [100.0] * 2, {"units=3": [90.0]})
        recs += [dict(r, stage="confirm", session="c1") for r in session("p", "c1", [100.0] * 2, {"units=3": [99.0]})]
        self.assertAlmostEqual(R.summarize(recs)["p"].cands["units=3"].ratio, 0.9)
        self.assertAlmostEqual(R.summarize(recs, ("confirm",))["p"].cands["units=3"].ratio, 0.99)

    def test_rejected_candidates_and_a_rejected_built_in_run_are_excluded(self):
        recs = session("p", "s1", [100.0] * 2, {"units=3": [90.0], "units=4": [80.0]})
        recs.append(probe("p", "s1", "units=4", "bits_changed"))
        ps = R.summarize(recs)["p"]
        self.assertEqual(sorted(ps.cands), ["units=3"])
        self.assertTrue(ps.excluded["units=4"].startswith("bits_changed"))
        recs.append(probe("p", "s1", "", "mismatch"))
        ps = R.summarize(recs)["p"]
        self.assertEqual(ps.cands, {})
        self.assertTrue(ps.excluded["units=3"].startswith("the built-in run: mismatch"))

    def test_a_twin_takes_its_slot_s_result(self):
        recs = session("p", "s1", [100.0, 101.0, 99.0], {"units=3": [90.0, 90.5]})
        recs += [probe("p", "s1", "units=4"), probe("p", "s1", "share_mib=16"), probe("p", "s1", "units=6", "dropped")]
        for text, twin in (("units=4", "units=3"), ("share_mib=16", ""), ("units=6", ""), ("units=1", "units=9")):
            recs.append({"kind": "same", "stage": "search", "session": "s1", "pid": "p", "text": text,
                         "same_as": twin})
        recs.append(probe("p", "s1", "units=1"))
        ps = R.summarize(recs)["p"]
        a, b = ps.cands["units=3"], ps.cands["units=4"]
        self.assertEqual((b.ratios, b.noises, b.same_as), (a.ratios, a.noises, "units=3"))
        self.assertEqual(ps.cands["share_mib=16"].ratios, [1.0])
        self.assertEqual(ps.cands["share_mib=16"].same_as, "")
        self.assertFalse(ps.cands["share_mib=16"].significant(0.0))
        self.assertTrue(ps.excluded["units=6"].startswith("dropped"))
        self.assertIn("which has no result", ps.excluded["units=1"])

    def test_probe_verdicts_combine(self):
        recs = [probe("p", "a", "x", "failed"), probe("p", "b", "x", "unverified"), probe("p", "c", "x", "applied"),
                probe("p", "a", "y", "applied"), probe("p", "b", "y", "mismatch"), probe("p", "c", "y", "applied"),
                probe("p", "a", "z", "failed")]
        st = R.probe_status(recs)
        self.assertEqual((st[("p", "x")][0], st[("p", "y")][0], st[("p", "z")][0]), ("applied", "mismatch", "failed"))

    def test_measured_texts(self):
        def recs(builtin):
            out = session("p", "s1", builtin, {"units=3": [90.0]})
            return out + [probe("p", "s1", "units=4", "failed"), probe("p", "s1", "units=6", "dropped"),
                          dict(timed("p", "s1", "units=1", 0.0), status="failed"),
                          {"kind": "same", "stage": "search", "session": "s1", "pid": "p", "text": "units=8",
                           "same_as": ""}]
        self.assertEqual(R.measured_texts(recs([100.0, 101.0]))["p"], {"", "units=3", "units=6", "units=8"})
        # One built-in run judges no candidate (summarize needs MIN_RUNS); a probe's rejection still stands.
        self.assertEqual(R.measured_texts(recs([100.0]))["p"], {"units=6"})


class TestResultsDB(TempDirCase):
    def test_append_only_and_cut_lines(self):
        db = R.ResultsDB(self.path("sub", "r.jsonl"))
        self.assertEqual(db.load(), [])
        self.assertEqual(db.append([{"a": 1}, {"b": 2}]), 2)
        with open(db.path, "a") as f:
            f.write('{"cut": ')
        db.append([{"c": 3}])
        got = db.load()
        self.assertEqual([sorted(set(r) - {"ts"}) for r in got], [["a"], ["b"], ["c"]])
        self.assertTrue(all("ts" in r for r in got))
        self.assertTrue(os.path.exists(db.path))


if __name__ == "__main__":
    unittest.main()
