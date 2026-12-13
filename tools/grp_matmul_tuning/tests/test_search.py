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
"""The v1 search: grid, then same-scope pairs of the best settings, then the class's cross candidates."""

import unittest

from grp_matmul_tuning import search as SR
from grp_matmul_tuning import space as SP
from grp_matmul_tuning.campaign import Campaign
from grp_matmul_tuning.tests.helpers import REPLAY, TempDirCase, fake_session, problem, tune_cli

A = problem(batch=8, tokens=8)
B = problem(batch=32, tokens=32)
C_ = problem(phase="prompt", batch=8, tokens=512)
NAMES = ["units", "share_chunks", "cost_wei_mult", "unit_order", "l2_frac", "subtile_rows", "prompt_units"]


def grid_ratios(p, good):
    return {SP.text(c): good.get(SP.text(c), 1.0) for c in SP.singles(p, NAMES)}


class TestSearch(unittest.TestCase):
    def plan(self, records, rounds=(), problems=(A, B), **kw):
        return SR.plan_round(list(problems), records, list(rounds), names=NAMES, **kw)

    def test_the_first_round_is_the_grid(self):
        plan = self.plan([])
        self.assertEqual(sorted(plan), sorted([A.pid, B.pid]))
        stage, cands = plan[A.pid]
        self.assertEqual(stage, SR.GRID)
        self.assertEqual(cands, SP.singles(A, NAMES))
        self.assertTrue(all(len(c) == 1 for c in cands))
        self.assertNotIn({"prompt_units": 8}, cands)

    def test_pairs_of_the_best_settings_per_scope(self):
        good = {"units=3": 0.90, "units=4": 0.93, "share_chunks=8": 0.92, "cost_wei_mult=32": 0.95,
                "unit_order=queue": 0.97, "l2_frac=0.65": 0.94, "subtile_rows=32": 0.96}
        recs = fake_session(A.pid, grid_ratios(A, good)) + fake_session(B.pid, grid_ratios(B, {}))
        best = SR.best_settings(SR.summarize(recs)[A.pid], A, 0.02, 3, NAMES)
        self.assertEqual(best["call"], [{"units": 3}, {"share_chunks": 8}, {"cost_wei_mult": 32.0}])
        self.assertEqual(best["plan"], [{"l2_frac": 0.65}, {"subtile_rows": 32}])
        plan = self.plan(recs)
        self.assertEqual(sorted(plan), [A.pid])
        stage, cands = plan[A.pid]
        self.assertEqual(stage, SR.PAIRS)
        self.assertEqual([SP.text(c) for c in cands],
                         ["units=3,share_chunks=8", "units=3,cost_wei_mult=32", "share_chunks=8,cost_wei_mult=32",
                          "l2_frac=0.65,subtile_rows=32"])

    def test_cross_waits_for_the_class_then_shares_its_winners(self):
        good = {"units=3": 0.90, "share_chunks=8": 0.92}
        recs = fake_session(A.pid, grid_ratios(A, good)) + fake_session(B.pid, grid_ratios(B, {"units=4": 0.9}))
        plan = self.plan(recs, ranges=False)
        self.assertEqual(list(plan), [A.pid])
        recs += fake_session(A.pid, {"units=3,share_chunks=8": 0.86})
        # The grid timed every single on both problems: only A's pair crosses to B.
        self.assertEqual(self.plan(recs, ranges=False), {B.pid: (SR.CROSS, [{"units": 3, "share_chunks": 8}])})
        recs += fake_session(B.pid, {"units=3,share_chunks=8": 0.95})
        self.assertEqual(self.plan(recs, ranges=False), {})

    def test_a_class_crosses_its_call_settings_while_another_phase_is_in_its_grid(self):
        recs = fake_session(A.pid, grid_ratios(A, {"units=3": 0.90, "share_chunks=8": 0.92}))
        recs += fake_session(B.pid, grid_ratios(B, {}))
        recs += fake_session(A.pid, {"units=3,share_chunks=8": 0.86})
        plan = self.plan(recs, problems=(A, B, C_), ranges=False)
        self.assertEqual(plan[B.pid], (SR.CROSS, [{"units": 3, "share_chunks": 8}]))
        self.assertEqual(plan[C_.pid][0], SR.GRID)

    def test_call_candidates_cross_within_a_tokens_range(self):
        # A (8 tokens) and B (32) take entries of their own; a2, of A's class and token count, takes A's.
        a2 = problem(model="tiny2", batch=8, tokens=8)
        recs = fake_session(A.pid, grid_ratios(A, {"units=3": 0.90, "share_chunks=8": 0.92}))
        recs += fake_session(A.pid, {"units=3,share_chunks=8": 0.86})
        recs += fake_session(B.pid, grid_ratios(B, {})) + fake_session(a2.pid, grid_ratios(a2, {}))
        self.assertEqual(self.plan(recs, problems=(A, B, a2)),
                         {a2.pid: (SR.CROSS, [{"units": 3, "share_chunks": 8}])})

    def test_plan_candidates_cross_over_the_dtype(self):
        recs = fake_session(A.pid, grid_ratios(A, {"l2_frac=0.65": 0.95}))
        recs += fake_session(C_.pid, grid_ratios(C_, {"l2_frac=0.65": 0.95, "subtile_rows=8": 0.95}))
        plan = self.plan(recs, problems=(A, C_))
        self.assertEqual(plan, {C_.pid: (SR.PAIRS, [{"l2_frac": 0.65, "subtile_rows": 8}])})
        recs += fake_session(C_.pid, {"l2_frac=0.65,subtile_rows=8": 0.92})
        self.assertEqual(self.plan(recs, problems=(A, C_)),
                         {A.pid: (SR.CROSS, [{"l2_frac": 0.65, "subtile_rows": 8}])})

    def test_plan_candidates_cross_over_every_team_of_the_dtype(self):
        a16 = problem(model="tiny16", batch=8, tokens=8, threads=16)
        recs = fake_session(C_.pid, grid_ratios(C_, {"l2_frac=0.65": 0.95, "subtile_rows=8": 0.95}))
        recs += fake_session(C_.pid, {"l2_frac=0.65,subtile_rows=8": 0.92})
        recs += fake_session(a16.pid, grid_ratios(a16, {}))
        self.assertEqual(self.plan(recs, problems=(C_, a16)),
                         {a16.pid: (SR.CROSS, [{"l2_frac": 0.65, "subtile_rows": 8}])})

    def test_call_candidates_cross_over_teams_when_entries_match_any_team(self):
        a16 = problem(model="tiny16", batch=8, tokens=8, threads=16)
        recs = fake_session(A.pid, grid_ratios(A, {"units=3": 0.90, "share_chunks=8": 0.92}))
        recs += fake_session(A.pid, {"units=3,share_chunks=8": 0.86})
        recs += fake_session(a16.pid, grid_ratios(a16, {}))
        self.assertEqual(self.plan(recs, problems=(A, a16)), {})
        self.assertEqual(self.plan(recs, problems=(A, a16), threads=False),
                         {a16.pid: (SR.CROSS, [{"units": 3, "share_chunks": 8}])})

    def test_a_candidate_without_a_result_is_tried_again_up_to_max_attempts(self):
        ratios = grid_ratios(A, {})
        recs = fake_session(A.pid, ratios, failed={"units=3"}) + fake_session(B.pid, grid_ratios(B, {}))
        rounds = [{"candidates": {A.pid: {"stage": "grid", "texts": sorted(ratios)}}}]
        self.assertEqual(self.plan(recs, rounds), {A.pid: (SR.GRID, [{"units": 3}])})
        self.assertEqual(self.plan(recs, rounds * 2), {})
        self.assertEqual(self.plan(recs, rounds * 2, max_attempts=3), {A.pid: (SR.GRID, [{"units": 3}])})


class TestSearchCommand(TempDirCase):
    def test_rounds_resume_and_wait_for_collection(self):
        w = self.path("w")
        rc, _ = tune_cli("problems", "-w", w, "--threads", "32", "--models", "granite_h_tiny", "--dtypes", "s8",
                         "--phases", "decode", "--batches", "8", "--replay", REPLAY)
        self.assertEqual(rc, 0)
        rc, out = tune_cli("search", "-w", w, "--settings", "units,share_chunks", "--repeats", "2")
        self.assertEqual(rc, 0, out)
        self.assertIn("round 1: grid: 8 candidates over 1 problems", out)
        with self.assertRaises(SystemExit):
            tune_cli("search", "-w", w)
        rc, out = tune_cli("search", "-w", w, "--force", "--no-sessions")
        self.assertIn("round 2: grid: 8 candidates", out)
        rc, out = tune_cli("search", "-w", w, "--force", "--no-sessions")
        self.assertIn("nothing left to time", out)

    def test_a_session_cut_off_is_collected_once_and_closed(self):
        w = self.path("w")
        tune_cli("problems", "-w", w, "--threads", "32", "--models", "granite_h_tiny", "--dtypes", "s8",
                 "--phases", "decode", "--batches", "8", "--replay", REPLAY)
        tune_cli("search", "-w", w, "--settings", "units", "--repeats", "1")
        rc, out = tune_cli("collect", "-w", w)
        self.assertIn("not finished", out)
        rc, out = tune_cli("collect", "-w", w, "--partial")
        self.assertIn("r001_s8_granite_h_tiny: 5 records (5 probes: 5 failed, 0 timed runs", out)
        rc, out = tune_cli("collect", "-w", w, "--partial")
        self.assertIn("0 records", out)
        rc, out = tune_cli("search", "-w", w)
        self.assertIn("round 2: grid: 4 candidates", out)

    def test_token_ranges_are_a_campaign_setting(self):
        for flags, want in (((), True), (("--no-token-ranges",), False)):
            w = self.path("w_%s" % want)
            rc, out = tune_cli("problems", "-w", w, "--threads", "32", "--models", "granite_h_tiny", "--dtypes", "s8",
                               "--phases", "decode", "--batches", "8,32", "--replay", REPLAY, *flags)
            self.assertEqual(rc, 0, out)
            self.assertIs(Campaign(w).c["token_ranges"], want)


if __name__ == "__main__":
    unittest.main()
