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
"""Winners, confirmation, the tuning file, its validation and first-match resolution."""

import copy
import dataclasses
import json
import os
import unittest

from grp_matmul_tuning import config as C
from grp_matmul_tuning import export as EX
from grp_matmul_tuning import problems as PR
from grp_matmul_tuning import space as SP
from grp_matmul_tuning.results import CandStat, summarize
from grp_matmul_tuning.tests.helpers import fake_session, problem

A = problem(batch=8, tokens=8)
B = problem(batch=32, tokens=32)
P = problem(phase="prompt", batch=8, tokens=512)
OTHER = problem(model="other", e=128, topk=8, h=2048, i=768)


def stat(text, ratios, noises):
    cs = CandStat(text)
    for k, (r, n) in enumerate(zip(ratios, noises)):
        cs.add("s%d" % k, r, n)
    return cs


class TestJudge(unittest.TestCase):
    def test_a_winner_gains_somewhere_regresses_nowhere_and_gains_overall(self):
        w = {"a": 1.0, "b": 1.0}
        cands = {
            "units=3": {"a": stat("units=3", [0.90], [0.01]), "b": stat("units=3", [1.00], [0.01])},
            "units=4": {"a": stat("units=4", [0.85], [0.01]), "b": stat("units=4", [1.05], [0.01])},
            "units=6": {"a": stat("units=6", [0.99], [0.01]), "b": stat("units=6", [0.99], [0.01])},
            "units=1": {"a": stat("units=1", [0.80], [0.01])},
        }
        self.assertEqual(EX.judge(cands, ["a", "b"], w, 0.02)[1], "units=3")
        self.assertIsNone(EX.judge({k: v for k, v in cands.items() if k != "units=3"}, ["a", "b"], w, 0.02))
        self.assertEqual(EX.judge(cands, ["a"], w, 0.02)[1], "units=1")
        self.assertEqual(EX.judge(cands, ["a", "b"], {"a": 0.01, "b": 1.0}, 0.0)[1], "units=6")

    def test_ties_go_to_fewer_settings(self):
        cands = {"units=3,share_chunks=8": {"a": stat("x", [0.9], [0.01])}, "units=3": {"a": stat("y", [0.9], [0.01])}}
        self.assertEqual(EX.judge(cands, ["a"], {}, 0.02)[1], "units=3")


class TestWinners(unittest.TestCase):
    def records(self):
        recs = fake_session(A.pid, {"units=3": 0.90, "share_chunks=8": 0.95, "units=3,share_chunks=8": 0.86,
                                    "l2_frac=0.65": 0.95, "u8_src=on": 1.03})
        recs += fake_session(B.pid, {"units=3": 0.93, "share_chunks=8": 0.97, "units=3,share_chunks=8": 0.90,
                                     "l2_frac=0.65": 0.96, "u8_src=on": 1.02})
        recs += fake_session(P.pid, {"prompt_units=8": 1.0, "l2_frac=0.65": 0.97, "u8_src=on": 1.01})
        return recs

    def test_a_class_winner_of_call_settings_and_a_dtype_winner_of_plan_settings(self):
        winners, notes = EX.select_winners(summarize(self.records()), [A, B, P], ranges=False)
        by = {w.entry_id: w for w in winners}
        self.assertEqual(sorted(by), ["s8.decode.e64.h1536.i512.k6.silu.t32", "s8.plan"])
        self.assertEqual(len(notes), 1)
        self.assertIn("s8.prompt", notes[0])
        w = by["s8.decode.e64.h1536.i512.k6.silu.t32"]
        self.assertEqual(w.text, "units=3,share_chunks=8")
        self.assertEqual(w.match, {"phase": "decode", "dtype": "s8", "act": "silu", "e": 64, "topk": 6, "h": 1536,
                                   "i": 512, "threads": 32})
        self.assertEqual(w.pinned, {"units": 3, "unit_order": "auto", "share_mib": 4.0, "share_chunks": 8,
                                    "share_min_steps": 2, "cost_wei_mult": 16.0})
        self.assertEqual(sorted(w.per_problem), sorted([A.pid, B.pid]))
        self.assertEqual(w.per_problem[A.pid]["signature"], EX.PL.digest("sig-units=3,share_chunks=8"))
        plan = by["s8.plan"]
        self.assertEqual((plan.text, plan.match, plan.problems), ("l2_frac=0.65", {"dtype": "s8"},
                                                                  [A.pid, B.pid, P.pid]))
        self.assertEqual(plan.pinned, {"l2_frac": 0.65, "subtile_rows": 16, "u8_src": "auto"})
        self.assertNotIn("threads", EX.select_winners(summarize(self.records()), [A, B, P], threads=False)[0][0].match)

    def test_an_entry_is_judged_on_every_team_its_match_holds_for(self):
        # A's class on 16 threads, where l2_frac=0.65 costs time: a plan entry holds for every team.
        a16 = problem(model="tiny16", batch=8, tokens=8, threads=16)
        recs = self.records() + fake_session(a16.pid, {"units=3": 0.90, "l2_frac=0.65": 1.05})
        winners, notes = EX.select_winners(summarize(recs), [A, B, P, a16])
        self.assertNotIn("s8.plan", [w.entry_id for w in winners])
        self.assertTrue(any(n.startswith("s8.plan") for n in notes), notes)
        call = [w for w in EX.select_winners(summarize(recs), [A, B, a16], threads=False, ranges=False)[0]
                if w.kind == EX.S.CALL]
        self.assertEqual(len(call), 1)
        self.assertEqual(sorted(call[0].problems), sorted([A.pid, B.pid, a16.pid]))

    def test_confirmation_and_the_configs_it_times(self):
        winners, _ = EX.select_winners(summarize(self.records()), [A, B, P], ranges=False)
        cands = EX.confirm_candidates(winners, [A, B, P])
        self.assertEqual(cands[A.pid], [{"units": 3, "share_chunks": 8}, {"l2_frac": 0.65},
                                        {"units": 3, "share_chunks": 8, "l2_frac": 0.65}])
        self.assertEqual(cands[P.pid], [{"l2_frac": 0.65}])
        conf = fake_session(A.pid, {"units=3,share_chunks=8": 0.92}, stage="confirm")
        conf += fake_session(B.pid, {"units=3,share_chunks=8": 1.0}, stage="confirm")
        summ = summarize(conf, ("confirm",))
        w = next(x for x in winners if x.kind == "call")
        ok, why, got = EX.confirmation(w, summ, {}, 0.02)
        self.assertTrue(ok, why)
        self.assertAlmostEqual(got[B.pid]["ratio"], 1.0)
        bad = summarize(fake_session(A.pid, {"units=3,share_chunks=8": 1.0}, stage="confirm"), ("confirm",))
        ok, why, _ = EX.confirmation(w, bad, {}, 0.02)
        self.assertFalse(ok)
        self.assertIn("not confirmed on " + B.pid, why)


class TestTokenRanges(unittest.TestCase):
    LO, HI = "s8.decode.e64.h1536.i512.k6.silu.t32.tok-16", "s8.decode.e64.h1536.i512.k6.silu.t32.tok17-"

    def records(self):
        # 8 tokens want 3 units per thread, 32 want 6: one entry for both takes 6 and costs A its gain.
        return (fake_session(A.pid, {"units=3": 0.90, "units=6": 0.97})
                + fake_session(B.pid, {"units=3": 1.0, "units=6": 0.92}))

    def test_a_class_splits_at_the_geometric_midpoints_of_its_token_counts(self):
        one, b128 = problem(batch=1, tokens=1), problem(batch=128, tokens=128)
        self.assertEqual(SP.token_ranges([one, A, B, b128]), {
            one.pid: (1, 2), A.pid: (3, 16), B.pid: (17, 64), b128.pid: (65, C.MAX_COUNT)})
        # A class timed at one token count, or two problems of one count, take no range.
        self.assertEqual(SP.token_ranges([A, P]), {})
        self.assertEqual(SP.token_ranges([A, problem(model="tiny2")]), {})
        # Teams split classes unless entries match any team.
        a16 = problem(model="tiny16", threads=16)
        self.assertEqual(SP.token_ranges([a16, B]), {})
        self.assertEqual(SP.token_ranges([a16, B], threads=False), {a16.pid: (1, 16), B.pid: (17, C.MAX_COUNT)})

    def test_each_range_takes_its_own_winner(self):
        winners, notes = EX.select_winners(summarize(self.records()), [A, B])
        self.assertEqual([n.split(":")[0] for n in notes], ["s8.plan"])
        by = {w.entry_id: w for w in winners}
        self.assertEqual(sorted(by), [self.LO, self.HI])
        self.assertEqual((by[self.LO].text, by[self.LO].problems), ("units=3", [A.pid]))
        self.assertEqual((by[self.HI].text, by[self.HI].problems), ("units=6", [B.pid]))
        self.assertEqual(by[self.LO].match["tokens"], {"min": 1, "max": 16})
        self.assertEqual(by[self.HI].match["tokens"], {"min": 17, "max": C.MAX_COUNT})
        one, _ = EX.select_winners(summarize(self.records()), [A, B], ranges=False)
        self.assertEqual([w.text for w in one], ["units=6"])
        self.assertAlmostEqual(one[0].per_problem[A.pid]["ratio"], 0.97, places=3)

    def test_the_file_resolves_a_call_by_its_tokens(self):
        winners, _ = EX.select_winners(summarize(self.records()), [A, B])
        doc = EX.build_doc(winners, {}, {})
        self.assertEqual(EX.validate_doc(doc), ([], ["no hardware block: the file applies on any CPU"]))
        self.assertIn("tokens=17-%d" % C.MAX_COUNT, EX.env_text(doc["entries"]))
        got = [EX.resolve(doc, dataclasses.replace(A.call(), tokens=t))[0] for t in (1, 8, 16, 17, 32, 5000)]
        self.assertEqual(got, [self.LO] * 3 + [self.HI] * 3)


class TestFile(unittest.TestCase):
    def doc(self):
        winners, _ = EX.select_winners(summarize(TestWinners().records()), [A, B, P], ranges=False)
        return EX.build_doc(winners, EX.parse_hw(["l2_kib=1024", "isa=avx512bf16+avx512fp16", "cores=96-"]),
                            {"note": "test"})

    def test_the_file_and_its_config_string(self):
        doc = self.doc()
        self.assertEqual((doc["format"], doc["version"]), ("zendnnl-grp-matmul-ntile-flat-parallel-tuning", 1))
        self.assertEqual(doc["hardware"], {"l2_kib": 1024, "isa": ["avx512bf16", "avx512fp16"], "cores": {"min": 96}})
        self.assertEqual([e["id"] for e in doc["entries"]], ["s8.decode.e64.h1536.i512.k6.silu.t32", "s8.plan"])
        self.assertEqual(doc["meta"]["note"], "test")
        self.assertEqual(EX.validate_doc(doc), ([], []))
        self.assertEqual(json.loads(json.dumps(doc)), doc)
        env = EX.env_text(doc["entries"])
        clauses, warnings = C.parse_config(env)
        self.assertEqual(warnings, [])
        self.assertEqual(env, "phase=decode,dtype=s8,act=silu,e=64,topk=6,h=1536,i=512,threads=32:units=3,"
                              "unit_order=auto,share_mib=4,share_chunks=8,share_min_steps=2,cost_wei_mult=16;"
                              "dtype=s8:l2_frac=0.65,subtile_rows=16,u8_src=auto")
        self.assertEqual(C.resolve_call(clauses, A.call())[0]["units"], 3)
        self.assertEqual(C.resolve_plan(clauses, "s8")[0]["l2_frac"], 0.65)

    def test_first_match_per_scope(self):
        doc = self.doc()
        self.assertEqual(EX.resolve(doc, A.call()),
                         ("s8.decode.e64.h1536.i512.k6.silu.t32", "s8.plan",
                          {"units": 3, "unit_order": "auto", "share_mib": 4.0, "share_chunks": 8, "share_min_steps": 2,
                           "cost_wei_mult": 16.0, "l2_frac": 0.65, "subtile_rows": 16, "u8_src": "auto"}, False))
        cid, pid, cfg, _ = EX.resolve(doc, P.call())
        self.assertEqual((cid, pid, sorted(cfg)), (None, "s8.plan", ["l2_frac", "subtile_rows", "u8_src"]))
        self.assertEqual(EX.resolve(doc, problem(dtype="bf16").call())[:3], (None, None, {}))
        self.assertEqual(EX.resolve(doc, problem(threads=16).call())[0], None)
        doc["entries"].insert(0, {"id": "busy", "match": {"dtype": "s8", "max_rows": {"min": 5, "max": 1000}},
                                  "config": {"units": 6}})
        self.assertTrue(EX.resolve(doc, A.call())[3])
        calls = [dataclasses.replace(A.call(), active=10, max_rows=m) for m in (3, 7)]
        self.assertEqual([EX.resolve(doc, c)[0] for c in calls], ["s8.decode.e64.h1536.i512.k6.silu.t32", "busy"])

    def test_a_profiled_problem_resolves_per_medoid(self):
        path = os.path.join(PR.INPUTS, "qwen3_30b", "int8", "qwen3_30b_moe_decode_bs8_fused_profiled.txt")
        if not os.path.exists(path):
            self.skipTest("no profiled inputs")
        p = problem(model="qwen3_30b", e=128, topk=8, h=2048, i=768, routing="profiled:" + path)
        calls = EX.problem_calls(p)
        self.assertEqual(len(calls), 200)
        self.assertTrue(all(c.phase == "decode" and c.active > 0 and c.max_rows <= 8 for c, _ in calls))
        doc = {"entries": [{"id": "small", "match": {"active": {"min": 0, "max": 20}}, "config": {"units": 3}}]}
        hits = sum(EX.resolve(doc, c)[0] == "small" for c, _ in calls)
        self.assertTrue(0 < hits < 200)

    def test_validation_names_what_the_library_would_refuse(self):
        good = self.doc()
        cases = [
            (lambda d: d.update(format="zendnnl-native-brgemm-tuning"), "format"),
            (lambda d: d.update(version=2), "version 2"),
            (lambda d: d.update(version=True), "version True"),
            (lambda d: d["hardware"].update(l2=1024), "unknown field 'l2'"),
            (lambda d: d["hardware"].update(l2_kib=1024.0), "hardware.l2_kib: 1024.0 never holds"),
            (lambda d: d["hardware"].update(l2_kib={"min": 5, "max": 1}), "min 5 above max 1 never holds"),
            (lambda d: d["hardware"].update(isa=["avx512f", 3]), "hardware.isa"),
            (lambda d: d["entries"][0]["match"].update(phase="both"), "filter phase takes no 'both'"),
            (lambda d: d["entries"][0]["match"].update(e={"min": 1, "max": "x"}), "match e has no clause form"),
            (lambda d: d["entries"][0]["match"].update(e={"min": 64}), "match e has no clause form"),
            (lambda d: d["entries"][0]["match"].update(e=-1), "filter e takes no '-1'"),
            (lambda d: d["entries"][0]["match"].update(rows=5), "unknown filter 'rows'"),
            (lambda d: d["entries"][0]["config"].update(units=0), "units takes no '0'"),
            (lambda d: d["entries"][0]["config"].update(units=2.5), "units takes no '2.5'"),
            (lambda d: d["entries"][0]["config"].update(unit_order="first"), "unit_order takes no 'first'"),
            (lambda d: d["entries"][0]["config"].update(nosuch=1), "unknown setting 'nosuch'"),
            (lambda d: d["entries"][0]["config"].update(l2_frac=0.5),
             "l2_frac is a plan setting and takes no phase filter"),
            (lambda d: d["entries"][1]["match"].update(e=64), "l2_frac is a plan setting and takes no shape filter"),
            (lambda d: d["entries"][1]["match"].update(act="silu"), "takes no shape filter"),
            (lambda d: d["entries"][1]["match"].update(dtype="bf16"), "u8_src takes only the dtypes"),
            (lambda d: d["entries"][1]["config"].update(wait_spins=1),
             "wait_spins is a process limit and takes no filter"),
            (lambda d: d["entries"][1].update(match={}, config={"wait_spins": 1}),
             "wait_spins is a process limit, which no entry sets"),
            (lambda d: d["entries"][1].update(config={}), "no config"),
            (lambda d: d["entries"].append("x"), "not an object"),
            (lambda d: d.update(entries={}), "entries is not a list"),
        ]
        for change, why in cases:
            d = copy.deepcopy(good)
            change(d)
            errors, _ = EX.validate_doc(d)
            self.assertTrue(any(why in e for e in errors), "%s: %s" % (why, errors))
        self.assertEqual(EX.validate_doc([])[0], ["the file is not a JSON object"])

    def test_a_later_entry_with_a_taken_id_is_dropped_as_the_library_drops_it(self):
        d = self.doc()
        d["entries"][1]["id"] = d["entries"][0]["id"]
        errors, _ = EX.validate_doc(d)
        self.assertTrue(any("an earlier entry has this id" in e for e in errors), errors)

    def test_warnings_no_hardware_and_a_shadowing_entry(self):
        d = self.doc()
        d["entries"][0]["config"]["heavy_light"] = True
        del d["hardware"]
        d["entries"].insert(0, {"id": "all-s8", "match": {"dtype": "s8"}, "config": {"units": 4}})
        errors, warnings = EX.validate_doc(d)
        self.assertEqual(errors, [])
        self.assertTrue(any("no hardware block" in w for w in warnings))
        self.assertTrue(any("(all-s8) comes first" in w and "(s8.decode" in w for w in warnings))
        self.assertTrue(any("no hardware block" in w for w in EX.validate_doc(dict(d, hardware={}))[1]))

    def test_unknown_keys_and_ids_the_loader_refuses(self):
        # A misspelled key reads as absent: "hardware" as any CPU, "match" as every call.
        errors = EX.validate_doc(dict(self.doc(), hardwre={"l2_kib": 1}))[0]
        self.assertTrue(any("unknown top-level key 'hardwre' (the file is not used)" in e for e in errors))
        for bad, why in (({"id": "x", "mtch": {"dtype": "s8"}, "config": {"units": 4}}, "unknown key 'mtch'"),
                         ({"id": "has space", "config": {"units": 4}}, "an id is"),
                         ({"id": "x" * 65, "config": {"units": 4}}, "an id is"),
                         ({"id": 3, "config": {"units": 4}}, "an id is")):
            d = self.doc()
            d["entries"].insert(0, bad)
            errors = EX.validate_doc(d)[0]
            self.assertTrue(any(why in e for e in errors), (bad, errors))
            self.assertEqual(EX.resolve(d, A.call())[0], "s8.decode.e64.h1536.i512.k6.silu.t32")

    def test_hardware_items(self):
        self.assertEqual(EX.parse_hw(["l3_cores=8|16", "l3_kib=-32768", "cores=96"]),
                         {"l3_cores": [8, 16], "l3_kib": {"max": 32768}, "cores": 96})
        for bad in ("l2=1", "cores", "cores=x", "isa=", "cores=-"):
            with self.assertRaises(ValueError, msg=bad):
                EX.parse_hw([bad])


if __name__ == "__main__":
    unittest.main()
