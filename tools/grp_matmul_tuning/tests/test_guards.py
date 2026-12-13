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
"""What keeps a file from shipping unchecked: ISA lists, the hardware block against the probes' machine, class
and plan winners judged together, results of problems defined otherwise, small samples, a broken driver,
records collected twice, --env keys."""

import json
import os
import re
import subprocess
import unittest

from grp_matmul_tuning import export as EX
from grp_matmul_tuning import planlog as PL
from grp_matmul_tuning import problems as PR
from grp_matmul_tuning import search as SR
from grp_matmul_tuning import session as SE
from grp_matmul_tuning import settings as S
from grp_matmul_tuning import space as SP
from grp_matmul_tuning import tune
from grp_matmul_tuning.campaign import Campaign
from grp_matmul_tuning.results import ResultsDB, measured_texts, summarize
from grp_matmul_tuning.tests.helpers import REPLAY, TempDirCase, fake_session, pending_dirs, problem, run_bash, tune_cli
from grp_matmul_tuning.tests import test_export as TE
from grp_matmul_tuning.tests.test_export import A, B, P

TURIN = {"l1d_kib": 48, "l2_kib": 1024, "l3_kib": 32768, "l3_cores": 8, "cores": 32,
         "isa": ["avx512f", "avx512bf16", "avx512vnni"]}


class TestHardware(unittest.TestCase):
    def test_an_isa_list_names_every_isa_the_machine_must_have(self):
        self.assertEqual(EX.parse_hw(["isa=avx512bf16+avx512vnni"]), {"isa": ["avx512bf16", "avx512vnni"]})
        with self.assertRaisesRegex(ValueError, "must all have"):
            EX.parse_hw(["isa=avx512bf16|avx512fp16"])
        with self.assertRaisesRegex(ValueError, "not among"):
            EX.parse_hw(["isa=avx512_bf16"])

    def test_a_block_holds_as_the_library_reads_it(self):
        def ok(hw):
            return EX.hardware_holds(hw, TURIN)[0]
        self.assertTrue(ok({}))
        self.assertTrue(ok({"l2_kib": 1024, "l3_cores": [8, 12], "cores": {"min": 16}, "isa": "avx512bf16"}))
        self.assertFalse(ok({"isa": ["avx512bf16", "avx512fp16"]}))
        self.assertFalse(ok({"cores": {"min": 96, "max": 192}}))
        self.assertFalse(ok({"l2_kib": [1024.0]}))
        self.assertFalse(ok({"isa": []}))
        self.assertFalse(ok(None))
        self.assertFalse(ok({"cores": {}}))
        self.assertFalse(ok({"cores": {"mn": 100000}}))
        self.assertEqual(EX.hardware_holds({"l3_cores": 12}, TURIN)[1], "l3_cores is 8")
        self.assertEqual(EX.hardware_holds({"cores": {}}, TURIN)[1], "cores takes {min, max}")

    def test_the_derived_block_is_the_machine_but_its_cpu_set(self):
        hw = EX.derived_hardware(TURIN)
        self.assertEqual(hw, {"l1d_kib": 48, "l2_kib": 1024, "l3_kib": 32768, "l3_cores": 8,
                              "isa": ["avx512f", "avx512bf16", "avx512vnni"]})
        self.assertTrue(EX.hardware_holds(hw, TURIN)[0])
        self.assertFalse(EX.hardware_holds(hw, dict(TURIN, isa=["avx512f"]))[0])

    def test_validation_reads_the_block_as_the_loader_does(self):
        base = {"format": EX.FORMAT, "version": EX.VERSION, "entries": []}

        def check(hw):
            return EX.validate_doc(dict(base, hardware=hw))
        self.assertIn("not an object", " ".join(check(None)[0]))
        self.assertIn("non-empty", " ".join(check({"isa": []})[0]))
        self.assertIn("never holds", " ".join(check({"isa": "avx512_bf16"})[0]))
        self.assertEqual(check({"l2_kib": [1024, 2048.0]})[0], [])
        self.assertIn("not integers", " ".join(check({"l2_kib": [1024, 2048.0]})[1]))
        self.assertIn("nothing else", " ".join(check({"cores": {}})[0]))
        self.assertIn("nothing else", " ".join(check({"cores": {"mn": 1}})[0]))
        self.assertIn("any CPU", " ".join(EX.validate_doc(base)[1]))

    def test_a_probe_keeps_the_librarys_hardware_line(self):
        text = ("[API    ][info   ][    0.100]: %s hardware: l1d_kib=48 l2_kib=1024 l3_kib=32768 l3_cores=8 "
                "cores=32 isa=avx512f+avx512bf16+avx512vnni" % PL.CONFIG_TAG)
        self.assertEqual(SE.hardware_line(text), TURIN)
        self.assertEqual(SE.hardware_line("%s hardware: cores=4 isa=-" % PL.CONFIG_TAG), {"cores": 4, "isa": []})
        self.assertIsNone(SE.hardware_line("no such line"))


class TestCombined(unittest.TestCase):
    def setUp(self):
        self.winners, _ = EX.select_winners(summarize(TE.TestWinners().records()), [A, B, P], ranges=False)
        self.c = next(w for w in self.winners if w.kind == "call")
        self.q = next(w for w in self.winners if w.kind == "plan")
        self.both = EX.SP.text(EX.S.ordered(dict(self.c.config, **self.q.config)))

    def confirm(self, both):
        recs = []
        for pid, r in ((A.pid, both[0]), (B.pid, both[1])):
            recs += fake_session(pid, {self.c.text: 0.92, self.q.text: 0.95, self.both: r}, stage="confirm")
        recs += fake_session(P.pid, {self.q.text: 0.95}, stage="confirm")
        return summarize(recs, ("confirm",))

    def test_a_plan_winner_regressing_with_a_class_winner_is_not_exported(self):
        out = EX.combined_failures(self.winners, self.confirm((1.05, 1.04)), {}, 0.02)
        self.assertEqual(list(out), [self.q.entry_id])
        self.assertIn(self.c.entry_id, out[self.q.entry_id])

    def test_a_combination_that_passes_keeps_both(self):
        self.assertEqual(EX.combined_failures(self.winners, self.confirm((0.88, 0.90)), {}, 0.02), {})

    def test_an_unconfirmed_combination_is_not_exported(self):
        recs = fake_session(A.pid, {self.c.text: 0.92, self.q.text: 0.95}, stage="confirm")
        out = EX.combined_failures(self.winners, summarize(recs, ("confirm",)), {}, 0.02)
        self.assertIn("not confirmed", out[self.q.entry_id])


class TestCampaign(TempDirCase):
    def test_problems_defined_otherwise_are_refused_and_their_results_left_out(self):
        p32, p64 = problem(threads=32), problem(threads=64)
        camp = Campaign.create(self.tmp, [p32], {"threads": 32})
        camp.db.append([{"kind": "timed", "stage": "search", "session": "r1", "pid": p32.pid, "text": "",
                         "status": "ok", "median_us": 100.0, "problem": p32.to_dict(), "run": "t0001"}])
        with self.assertRaisesRegex(ValueError, "defined otherwise"):
            Campaign.create(self.tmp, [p64], {"threads": 64})
        self.assertEqual(Campaign.create(self.tmp, [p64], {"threads": 64}, force=True).records(), [])
        self.assertEqual(len(Campaign.create(self.tmp, [p32], {"threads": 32}, force=True).records()), 1)

    def test_the_hardware_the_probes_saw(self):
        camp = Campaign.create(self.tmp, [problem()], {"threads": 32})
        probe = {"kind": "probe", "stage": "search", "pid": "x", "text": "", "run": "p0001"}
        camp.db.append([dict(probe, session="r1", hardware=TURIN)])
        self.assertEqual(camp.hardware(), (TURIN, []))
        camp.db.append([dict(probe, session="r2", hardware=dict(TURIN, l3_cores=12))])
        facts, differ = camp.hardware()
        self.assertIsNone(facts)
        self.assertEqual(len(differ), 2)


class TestSamples(unittest.TestCase):
    def test_a_candidate_timed_once_takes_the_builtins_spread(self):
        recs = [r for r in fake_session("p", {"units=3": 0.9})
                if not (r["kind"] == "timed" and r["text"] and r["repeat"] > 0)]
        cs = summarize(recs, z=2.0)["p"].cands["units=3"]
        self.assertGreater(cs.noises[0], 0.0)

    def test_one_builtin_run_judges_nothing(self):
        recs = [r for r in fake_session("p", {"units=3": 0.9})
                if not (r["kind"] == "timed" and not r["text"] and r["repeat"] > 0)]
        ps = summarize(recs)["p"]
        self.assertNotIn("units=3", ps.cands)
        self.assertIn("fewer than 2 good built-in runs", ps.excluded["units=3"])

    def test_a_session_whose_builtin_probe_failed_measures_nothing(self):
        recs = fake_session("p", {"units=3": 0.9})
        self.assertEqual(measured_texts(recs)["p"], {"", "units=3"})
        for r in recs:
            if r["kind"] == "probe" and not r["text"]:
                r["status"] = "no_log"
        self.assertEqual(measured_texts(recs).get("p", set()), set())


class TestStore(TempDirCase):
    def test_a_session_collected_twice_counts_once(self):
        db = ResultsDB(self.path("results.jsonl"))
        recs = fake_session("p", {"units=3": 0.9})
        db.append(recs)
        db.append(recs)
        self.assertEqual(len(db.load()), len(recs))


class TestBrokenDriver(unittest.TestCase):
    def rounds(self):
        broken = fake_session("p", {"units=3": 0.9})
        for r in broken:
            r["round"] = 1
            if r["kind"] == "probe":
                r["status"] = "no_log"
        good = fake_session("p", {"units=3": 0.9})
        for r in good:
            r["round"] = 2
        return broken, good

    def test_a_fixed_driver_recovers_the_campaign(self):
        broken, good = self.rounds()
        ps = summarize(broken)["p"]
        self.assertEqual(ps.cands, {})
        self.assertIn("the built-in run: no_log", ps.excluded["units=3"])
        ps = summarize(broken + good)["p"]
        self.assertAlmostEqual(ps.cands["units=3"].ratio, 0.9, places=3)
        self.assertEqual(ps.excluded, {})
        plans = [{"round": 1, "candidates": {"p": {"texts": ["units=3"]}}},
                 {"round": 2, "candidates": {"p": {"texts": ["units=3"]}}}]
        self.assertEqual(SR.attempts(plans, broken)["p"]["units=3"], 1)
        self.assertEqual(SR.attempts(plans, broken + good)["p"]["units=3"], 1)


class TestCombinedAgainstTheClass(unittest.TestCase):
    setUp = TestCombined.setUp

    def test_a_plan_winner_costing_a_class_its_gain_is_not_exported(self):
        recs = []
        for pid in (A.pid, B.pid):
            recs += fake_session(pid, {self.c.text: 0.85, self.q.text: 0.95, self.both: 0.95}, stage="confirm")
        recs += fake_session(P.pid, {self.q.text: 0.95}, stage="confirm")
        out = EX.combined_failures(self.winners, summarize(recs, ("confirm",)), {}, 0.02)
        self.assertIn("alone 0.85", out[self.q.entry_id])


class TestHardwareCores(TempDirCase):
    def test_probes_that_differ_only_in_cores_agree(self):
        camp = Campaign.create(self.tmp, [problem()], {"threads": 32})
        probe = {"kind": "probe", "stage": "search", "pid": "x", "text": "", "run": "p0001"}
        camp.db.append([dict(probe, session="r1", hardware=TURIN),
                        dict(probe, session="r2", hardware=dict(TURIN, cores=31))])
        facts, differ = camp.hardware()
        self.assertEqual(differ, [])
        self.assertEqual(facts, {k: v for k, v in TURIN.items() if k != "cores"})


class TestOmpAndDriver(TempDirCase):
    def test_iomp_runs_as_vllm_does(self):
        man = SE.build_manifest("r001_s8_tiny", "search", 1, [problem(threads=3)], {}, ["/bin/true"],
                                {"omp": "iomp", "preload": "/x/libiomp5.so"})
        text = SE.script_text(man)
        self.assertIn("OMP_REQ=iomp", text)
        self.assertIn('KMP_AFFINITY="granularity=fine,explicit,proclist=[$PROCLIST]"', text)
        self.assertIn("PRELOAD=/x/libiomp5.so", text)
        iomp = text[text.index('if [ "$OMP_KIND" = iomp ]'):text.index("export KMP_AFFINITY")]
        self.assertIn("unset OMP_PROC_BIND OMP_PLACES", iomp)
        func = text[text.index("cpu_list() {"):text.index("PROCLIST=")]
        got = subprocess.run(["bash", "-c", func + "cpu_list 3"], capture_output=True, text=True).stdout.strip()
        self.assertEqual(got, ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:3]))

    def test_a_session_records_its_driver_build(self):
        w = self.path("w")
        rc, out = tune_cli("problems", "-w", w, "--threads", "4", "--models", "granite_h_tiny", "--dtypes", "s8",
                           "--phases", "decode", "--batches", "8", "--replay", REPLAY)
        self.assertEqual(rc, 0, out)
        rc, out = tune_cli("session", "-w", w, "--config", "units=3", "--repeats", "1", "--iters", "1",
                           "--layers", "1", "--warmup", "0")
        self.assertEqual(rc, 0, out)
        sdir = pending_dirs(w)[0]
        self.assertEqual(run_bash(sdir).returncode, 0)
        rc, out = tune_cli("collect", "-w", w)
        self.assertEqual(rc, 0, out)
        recs = Campaign(w).records()
        drivers = {r.get("driver") for r in recs}
        self.assertEqual(len(drivers), 1)
        self.assertEqual(len(drivers.pop() or ""), 64)
        # The binding the session's host gave its runs goes with the records too.
        self.assertEqual({r.get("omp") for r in recs}, {SE.session_binding(sdir)[0]})
        self.assertIn(SE.session_binding(sdir)[0], ("gomp", "iomp"))

    def test_a_run_preloads_the_sessions_libraries_only(self):
        w = self.path("w")
        rc, out = tune_cli("problems", "-w", w, "--threads", "2", "--models", "granite_h_tiny", "--dtypes", "s8",
                           "--phases", "decode", "--batches", "8", "--replay", REPLAY)
        self.assertEqual(rc, 0, out)
        rc, out = tune_cli("session", "-w", w, "--config", "units=3", "--repeats", "1", "--iters", "1",
                           "--layers", "1", "--warmup", "0", "--omp", "gomp")
        self.assertEqual(rc, 0, out)
        sdir = pending_dirs(w)[0]
        driver = self.path("driver.sh")
        with open(driver, "w") as f:
            f.write('#!/bin/bash\necho "LD_PRELOAD=${LD_PRELOAD:-none} OMP_PROC_BIND=${OMP_PROC_BIND:-none}"\n')
        os.chmod(driver, 0o755)
        run_bash(sdir, {"GMT_REPLAY": driver, "LD_PRELOAD": self.path("inherited.so")})
        with open(os.path.join(sdir, "out", "p0001.txt")) as f:
            self.assertIn("LD_PRELOAD=none OMP_PROC_BIND=close", f.read())
        self.assertEqual(SE.session_binding(sdir), ("gomp", ""))

    def test_a_file_takes_the_binding_its_sessions_ran_with(self):
        recs = [{"kind": "probe", "stage": "search", "omp": "iomp"},
                {"kind": "probe", "stage": "confirm", "omp": "iomp"},
                {"kind": "probe", "stage": "ab", "omp": "gomp"},
                {"kind": "probe", "stage": "search", "omp": None}]
        self.assertEqual(tune.file_drivers(recs, "omp"), ["iomp"])
        self.assertEqual(tune.file_drivers(recs + [{"kind": "probe", "stage": "search", "omp": "gomp"}], "omp"),
                         ["gomp", "iomp"])


class TestTwinsAndAttempts(unittest.TestCase):
    @staticmethod
    def session(sid, builtin_runs, timed=("units=3", "ok"), probe="applied"):
        def rec(kind, text, **kw):
            return dict({"kind": kind, "stage": "search", "session": sid, "pid": "p", "text": text}, **kw)
        recs = [rec("probe", "", status="applied"), rec("probe", "units=3", status=probe),
                rec("same", "units=4", same_as="units=3")]
        recs += [rec("timed", "", status="ok", median_us=100.0, repeat=k) for k in range(builtin_runs)]
        recs.append(rec("timed", timed[0], status=timed[1], median_us=90.0, repeat=0))
        return recs

    def test_a_twin_counts_only_when_its_slot_was_timed_in_its_session(self):
        self.assertIn("units=4", measured_texts(self.session("s1", 2))["p"])
        self.assertNotIn("units=4", measured_texts(self.session("s1", 2, ("units=3", "failed")))["p"])
        self.assertNotIn("units=4", measured_texts(self.session("s1", 2, probe="mismatch"))["p"])

    def test_a_session_with_too_few_built_in_runs_judges_nothing(self):
        got = measured_texts(self.session("s1", 1))["p"]
        self.assertNotIn("units=3", got)
        self.assertNotIn("units=4", got)
        self.assertEqual({"units=3", "units=4"} & measured_texts(self.session("s1", 2))["p"], {"units=3", "units=4"})

    def test_a_twin_keeps_the_ratios_of_sessions_that_judged_it(self):
        recs = self.session("s1", 4) + self.session("s2", 4, ("units=3", "failed"))
        ps = summarize(recs)["p"]
        self.assertIn("units=4", ps.cands)
        self.assertEqual(ps.cands["units=4"].sessions, ["s1"])
        self.assertNotIn("units=4", ps.excluded)

    def test_rounds_for_another_definition_of_a_problem_are_no_attempts(self):
        old, new = problem(routing="zipf:1.0").to_dict(), problem(routing="zipf:1.5").to_dict()
        rounds = [{"round": 1, "candidates": {"p": {"stage": "grid", "texts": ["units=3"], "problem": old}}},
                  {"round": 2, "candidates": {"p": {"stage": "grid", "texts": ["units=3"], "problem": new}}},
                  {"round": 3, "candidates": {"p": {"stage": "grid", "texts": ["units=3"]}}}]
        self.assertEqual(SR.attempts(rounds, (), {"p": new})["p"]["units=3"], 2)
        self.assertEqual(SR.attempts(rounds)["p"]["units=3"], 3)

    def test_problems_take_the_routed_api_only(self):
        with self.assertRaises(SystemExit):
            tune_cli("problems", "--api", "grouped")


class TestInputsAndSessions(TempDirCase):
    def test_a_short_m_list_is_padded_with_its_last_value(self):
        path = self.path("profiled.txt")
        with open(path, "w") as f:
            f.write("2, 1, 1536, 1024\n3, 4:2, 1536, 1024  # freq=5\n")
        self.assertEqual(PR.read_profiled(path), [((1, 1), 1), ((4, 2, 2), 5)])

    def test_groups_of_one_model_and_dtype_get_their_own_sessions(self):
        probs = [problem(phase="decode"), problem(phase="prompt", batch=8, tokens=512, h=2048)]
        root = self.path("w")
        os.makedirs(os.path.join(root, "sessions"))

        class Camp:
            problems = probs

            @staticmethod
            def path(*parts):
                return os.path.join(root, *parts)
        params = {"repeats": 1, "layers": 1, "iters": 1, "warmup": 0, "seed": 1, "dedup": True}
        scripts = tune.write_sessions(Camp, "r", 1, "search", {p.pid: [{"l2_frac": 0.65}] for p in probs}, params,
                                      REPLAY)
        self.assertEqual(len({os.path.dirname(s) for s in scripts}), 2)


class TestProductionRuns(TempDirCase):
    def test_layers_keep_the_weights_cold(self):
        tiny_bs1 = problem(e=64, h=1536, i=512, topk=6, tokens=1, dtype="s8")
        self.assertGreater(SE.cold_layers([tiny_bs1]), 16)
        self.assertEqual(SE.cold_layers([problem(phase="prompt", tokens=4096, h=4096, i=14336, e=8, topk=2)]), 4)
        self.assertLessEqual(SE.cold_layers([tiny_bs1], l3_bytes=1 << 40), 64)
        big = problem(e=8, h=4096, i=14336, topk=2, tokens=1, dtype="bf16")
        self.assertLessEqual(SE.cold_layers([big], l3_bytes=1 << 40) * 8 * SE.resident_expert_bytes(big),
                             SE.MAX_WEIGHT_BYTES)
        # 21 GiB of weights a layer, 44.1 GiB with its packs: one fits the 48 GiB cap; twice the experts, none.
        self.assertEqual(SE.cold_layers([problem(e=64, h=4096, i=14336, topk=8, dtype="bf16")]), 1)
        with self.assertRaisesRegex(ValueError, "88.2 GiB of weights, packs and scales pass the 48 GiB"):
            SE.cold_layers([problem(e=128, h=4096, i=14336, topk=8, dtype="bf16")])
        # s4's scales and compensation come per group: 27.6 GiB a layer at groups of 8 rows, 12.1 GiB at 128.
        s4 = dict(e=64, h=4096, i=14336, topk=8, dtype="s4")
        self.assertAlmostEqual(64 * SE.resident_expert_bytes(problem(group=8, **s4)) / (1 << 30), 27.6, delta=0.05)
        self.assertEqual(SE.cold_layers([problem(group=8, **s4)]), 1)
        self.assertEqual(SE.cold_layers([problem(group=128, **s4)]), 3)
        man = SE.build_manifest("r001_s8_tiny", "search", 1, [tiny_bs1], {}, ["/bin/true"], {"layers": "auto"})
        self.assertEqual(man["layers"], SE.cold_layers([tiny_bs1]))

    def test_auto_binding_is_vllms_when_the_preload_has_libiomp5(self):
        def omp(params):
            return SE.build_manifest("r001_s8_tiny", "search", 1, [problem()], {}, ["/bin/true"], params)["omp"]
        self.assertEqual(omp({"omp": "auto", "preload": "/x/libtcmalloc_minimal.so.4:/x/libiomp5.so"}), "iomp")
        self.assertEqual(omp({"omp": "auto", "preload": ""}), "gomp")
        lib = self.path("env", "lib")
        os.makedirs(lib)
        open(os.path.join(lib, "libiomp5.so"), "w").close()
        self.assertIn(os.path.join(lib, "libiomp5.so"), SE.default_preload(self.path("env")))
        self.assertNotIn("libiomp5", SE.default_preload(""))

    def test_a_session_runs_on_one_numa_node(self):
        text = SE.script_text(SE.build_manifest("r001_s8_tiny", "search", 1, [problem(threads=1)], {}, ["/bin/true"],
                                                {}))
        self.assertIn('"${TASKSET[@]}" "${cmd[@]}"', text)
        self.assertIn("GMT_ALLOW_NUMA_SPAN", text)
        func = text[text.index("cpu_list() {"):text.index('TASKSET=()')]
        got = subprocess.run(["bash", "-c", "THREADS=1\n" + func + 'echo "$NUMA"'], capture_output=True,
                             text=True).stdout.strip()
        self.assertRegex(got, r"^[0-9]+$")

    def test_the_host_that_runs_a_session_decides_its_binding(self):
        man = SE.build_manifest("r001_s8_tiny", "search", 1, [problem()], {}, ["/bin/true"],
                                {"omp": "auto", "preload": "/x/libiomp5.so", "preload_auto": True})
        self.assertEqual((man["omp_request"], man["preload_auto"]), ("auto", True))
        text = SE.script_text(man)
        part = text[text.index("PRELOAD_OK=''"):text.index("# The driver build")]
        lib = self.path("libiomp5.so")
        open(lib, "w").close()
        os.makedirs(self.path("env", "lib"))
        open(self.path("env", "lib", "libiomp5.so"), "w").close()

        def binding(req, preload, auto=0, prefix=""):
            head = "OMP_REQ=%s\nPRELOAD=%s\nPRELOAD_AUTO=%d\n" % (req, preload, auto)
            return subprocess.run(["bash", "-c", head + part + 'echo "$OMP_KIND|$OMP_NOTE|$PRELOAD_OK"'],
                                  capture_output=True, text=True,
                                  env=dict(os.environ, CONDA_PREFIX=prefix)).stdout.strip()
        missing = self.path("none", "libiomp5.so")
        self.assertEqual(binding("auto", lib), "iomp||" + lib)
        self.assertTrue(binding("auto", missing).startswith("gomp|warning: no libiomp5"))
        self.assertTrue(binding("iomp", missing).startswith("iomp|error: --omp iomp"))
        self.assertEqual(binding("gomp", lib), "gomp||" + lib)
        # A bare name is the loader's to find; a found list takes this host's libiomp5 where it has none.
        self.assertEqual(binding("auto", "libiomp5.so"), "iomp||libiomp5.so")
        self.assertTrue(binding("auto", missing, 1, self.path("env")).startswith("iomp||"))
        self.assertIn(self.path("env", "lib", "libiomp5.so"), binding("auto", missing, 1, self.path("env")))
        self.assertTrue(binding("auto", missing, 0, self.path("env")).startswith("gomp|"))
        self.assertIn("case $OMP_NOTE in error:*) return 1 ;; esac", text)

    def test_a_host_without_taskset_runs_no_session(self):
        text = SE.script_text(SE.build_manifest("r001_s8_tiny", "search", 1, [problem()], {}, ["/bin/true"], {}))
        start = text.index('    if [ "${#TASKSET[@]}" -eq 0 ]')
        guard = text[start:text.index("    fi\n", start) + len("    fi\n")]

        def run(allow):
            return subprocess.run(["bash", "-c", "f() {\n%s    echo ran\n}\nTASKSET=()\nf" % guard],
                                  capture_output=True, text=True,
                                  env=dict(os.environ, GMT_ALLOW_NUMA_SPAN=allow)).stdout
        self.assertIn("error: no taskset", run("0"))
        self.assertNotIn("ran", run("0"))
        self.assertIn("ran", run("1"))

    def test_an_ab_probes_every_timed_layer(self):
        probs = [problem()]
        drivers = [("main", ["/bin/a"]), ("branch", ["/bin/b"])]
        man = SE.build_manifest("ab001_s8_tiny", "ab", 1, probs, {}, ["/bin/a"], {"layers": 12}, drivers)
        probes = [r["argv"] for r in man["runs"] if r["kind"] == "probe"]
        self.assertEqual(len(probes), 2)
        for argv in probes:
            self.assertEqual(argv[argv.index("--layers") + 1], "12")
            self.assertEqual(argv[argv.index("--check") + 1], "1")
        man = SE.build_manifest("r001_s8_tiny", "search", 1, probs, {}, ["/bin/a"], {"layers": 12})
        argv = next(r["argv"] for r in man["runs"] if r["kind"] == "probe")
        self.assertEqual(argv[argv.index("--layers") + 1], "1")

    def test_layers_follow_the_experts_a_profiled_call_reaches(self):
        path = self.path("skewed.txt")
        with open(path, "w") as f:
            f.write("# DECODE skewed: tokens=8\n")
            for k in range(4):
                f.write("6, 8:8:8:8:8:8, 1536, 1024, 100, s8:s8:s8, true, 20, 6, 2, 1536, 1, 128  # freq=%d\n"
                        % (k + 1))
        skewed = problem(routing="profiled:" + path)
        self.assertEqual(SE.call_experts(skewed), 6.0)
        self.assertGreater(SE.call_experts(problem()), 6.0)
        # Six experts of 2.25 MiB a call: 57 layers read three times 256 MiB (uniform routing's 35 take 10).
        self.assertEqual(SE.cold_layers([skewed]), 57)
        self.assertEqual(SE.cold_layers([problem(routing="uniform")]), 10)

    def test_a_ranged_profiled_problem_reads_only_the_calls_of_its_range(self):
        def profile(name, tokens):
            path = self.path(name)
            with open(path, "w") as f:
                f.write("# DECODE %s: tokens=%d\n" % (name, max(tokens)))
                for k, t in enumerate(tokens):
                    # Every other medoid weighted by a "# freq=N" line of its own, as the replay reads them.
                    line = "6, %s, 1536, 1024, 100, s8:s8:s8, true, 20, 6, 2, 1536, 1, 128" % ":".join([str(t)] * 6)
                    f.write("# freq=%d\n%s\n" % (10 * t, line) if k % 2 else "%s  # freq=%d\n" % (line, t))
            return "profiled:" + path
        bs7 = problem(batch=7, tokens=7, routing=profile("bs7.txt", [7, 7]))
        bs8 = problem(batch=8, tokens=8, routing=profile("bs8.txt", [8, 7, 8]))
        self.assertEqual(PR.read_profiled(bs8.routing[9:]), [((8,) * 6, 8), ((7,) * 6, 70), ((8,) * 6, 8)])
        ranges = SP.token_ranges([bs7, bs8])
        self.assertEqual((ranges[bs7.pid], ranges[bs8.pid][0]), ((1, 7), 8))
        got, notes = PR.range_routings([bs7, bs8], ranges, self.path("w", "routings"))
        self.assertEqual(got[0], bs7)
        path = got[1].routing[len("profiled:"):]
        self.assertRegex(os.path.basename(path), r"^%s\.[0-9a-f]{12}\.txt$" % re.escape(bs8.pid))
        # The 7-token medoid leaves with its freq line: the next medoid keeps its own weight.
        self.assertEqual(PR.read_profiled(path), [((8,) * 6, 8), ((8,) * 6, 8)])
        self.assertEqual(PR.profiled_tokens(path), 8)
        self.assertIn("1 of 3 medoids outside tokens 8-", notes[0])
        # Other medoids, another file: the problem's definition changes with them.
        bs8b = problem(batch=8, tokens=8, routing=profile("bs8b.txt", [8, 7, 8, 8]))
        again = PR.range_routings([bs7, bs8b], ranges, self.path("w", "routings"))[0][1]
        self.assertNotEqual(again.routing, got[1].routing)
        self.assertTrue(os.path.exists(path))

    def test_l3_mib_sets_the_l3_auto_layers_size_from(self):
        w = self.path("w")
        rc, out = tune_cli("problems", "-w", w, "--threads", "32", "--models", "granite_h_tiny", "--dtypes", "s8",
                           "--phases", "decode", "--batches", "1", "--replay", REPLAY)
        self.assertEqual(rc, 0, out)
        args = tune.build_parser().parse_args(["search", "-w", w, "--l3-mib", "384"])
        self.assertEqual(tune._run_params(Campaign(w), args)["l3_bytes"], 384 << 20)
        self.assertEqual(Campaign(w).c["l3_bytes"], 384 << 20)

    def test_auto_layers_take_the_l3_fixed_at_the_first_sessions(self):
        w = self.path("w")
        rc, out = tune_cli("problems", "-w", w, "--threads", "32", "--models", "granite_h_tiny", "--dtypes", "s8",
                           "--phases", "decode", "--batches", "1", "--replay", REPLAY)
        self.assertEqual(rc, 0, out)
        camp = Campaign(w)
        args = tune.build_parser().parse_args(["search", "-w", w])
        team_l3 = tune._team_l3
        try:
            tune._team_l3 = lambda c: None
            first = tune._run_params(camp, args)
            tune._team_l3 = lambda c: 128 << 20
            later = tune._run_params(Campaign(w), args)
        finally:
            tune._team_l3 = team_l3
        self.assertEqual(first["l3_bytes"], SE.DEFAULT_L3_BYTES)
        self.assertEqual(later["l3_bytes"], SE.DEFAULT_L3_BYTES)
        self.assertEqual(Campaign(w).c["l3_bytes"], SE.DEFAULT_L3_BYTES)

    def test_a_file_counts_the_builds_of_its_search_and_confirm_sessions(self):
        recs = [{"kind": "probe", "stage": "search", "driver": "aaaa"},
                {"kind": "probe", "stage": "confirm", "driver": "aaaa"},
                {"kind": "probe", "stage": "ab", "driver": "0=aaaa 1=bbbb "},
                {"kind": "timed", "stage": "search", "driver": "cccc"}]
        self.assertEqual(tune.file_drivers(recs), ["aaaa"])


class TestDriverAB(TempDirCase):
    def ab(self, driver_b):
        w = self.path("w")
        rc, out = tune_cli("problems", "-w", w, "--threads", "2", "--models", "granite_h_tiny", "--dtypes", "s8",
                           "--phases", "decode", "--batches", "8", "--replay", REPLAY)
        self.assertEqual(rc, 0, out)
        rc, out = tune_cli("ab", "-w", w, "--driver-a", REPLAY, "--driver-b", driver_b, "--label-a", "main",
                           "--label-b", "branch", "--repeats", "3", "--iters", "5", "--warmup", "0", "--layers", "1")
        self.assertEqual(rc, 0, out)
        for sdir in pending_dirs(w):
            r = run_bash(sdir)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        self.assertEqual(tune_cli("collect", "-w", w)[0], 0)
        rc, out = tune_cli("ab-report", "-w", w, "--json")
        self.assertEqual(rc, 0, out)
        return json.loads(out)

    def test_a_faster_build_shows_faster_with_the_same_bits(self):
        doc = self.ab("env GMT_SYNTH_SCALE=0.8 " + REPLAY)
        self.assertEqual((doc["a"], doc["b"]), ("main", "branch"))
        row = doc["problems"][0]
        self.assertEqual(row["verdict"], "faster")
        self.assertAlmostEqual(row["b_over_a"], 0.8, delta=0.05)
        self.assertGreater(doc["speedup"], 1.15)

    def test_a_build_writing_other_bits_is_excluded(self):
        doc = self.ab("env GMT_SYNTH_BITS=units=2 " + REPLAY)
        row = doc["problems"][0]
        self.assertEqual(row["verdict"], "excluded")
        self.assertIn("bits_changed", row["why"])


class TestEntryText(unittest.TestCase):
    def test_a_key_that_would_write_settings_of_its_own_drops_the_entry(self):
        for e in ({"id": "a", "config": {"units=7,share_mib": 0}},
                  {"id": "a", "match": {"e=1:units": 7}, "config": {"units": 7}}):
            c, why = EX.entry_clause(e)
            self.assertIsNone(c)
            self.assertIn("is not a name", why)

    def test_every_builtin_parses_as_the_library_reads_it(self):
        for s in S.SETTINGS:
            self.assertEqual(s.parse(s.builtin_text), s.builtin, s.name)
        self.assertEqual(S.BY_NAME["l2_frac"].parse("auto"), 0.8)
        with self.assertRaises(ValueError):
            S.BY_NAME["l2_frac"].parse("0x1")


class TestEnvKeys(unittest.TestCase):
    def test_keys_are_variable_names(self):
        self.assertEqual(tune._env_items(["OMP_WAIT_POLICY=passive"]), {"OMP_WAIT_POLICY": "passive"})
        for bad in ("A B=1", "X;rm=1", "1X=2", "ZENDNNL_GRP_MATMUL_ALGO=3", "=1"):
            with self.assertRaises(SystemExit):
                tune._env_items([bad])


if __name__ == "__main__":
    unittest.main()
