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
"""Session scripts: the run order, the shell script, its signatures and dedup, and its environment."""

import filecmp
import os
import shlex
import shutil
import subprocess
import unittest

from grp_matmul_tuning import config as C
from grp_matmul_tuning import planlog as PL
from grp_matmul_tuning import session as SE
from grp_matmul_tuning.backends import synthetic
from grp_matmul_tuning.tests.helpers import REPLAY, SYNTH_ENV, TempDirCase, line, problem, read, run_bash

DECODE = problem(phase="decode", batch=8, tokens=8)
PROMPT = problem(phase="prompt", batch=8, tokens=512)
# unit_order=own is the built-in order of 32 threads over L3 domains of 8 cores; sweep_rows=32 changes no prompt
# call of 512 tokens; share_mib=1 shares as share_mib=0 does.
CANDS = {DECODE.pid: [{"units": 3}, {"unit_order": "own"}, {"share_mib": 0.0}, {"share_mib": 1.0}, {"l2_frac": 0.65},
                      {"units": 3}],
         PROMPT.pid: [{"prompt_units": 8}, {"sweep_rows": 32}, {"heavy_light": "off"}]}
PARAMS = {"repeats": 2, "layers": 1, "iters": 5, "warmup": 1, "seed": 1, "dedup": True}


def manifest(sid="r001_s8_tiny", params=None, cands=None):
    return SE.build_manifest(sid, "search", 1, [DECODE, PROMPT], cands or CANDS, shlex.split(REPLAY),
                             dict(PARAMS, **(params or {})))


class TestManifest(unittest.TestCase):
    def test_slots_and_their_clauses(self):
        man = manifest()
        slots = man["slots"][DECODE.pid]
        self.assertEqual([s["text"] for s in slots],
                         ["", "units=3", "unit_order=own", "share_mib=0", "share_mib=1", "l2_frac=0.65"])
        self.assertEqual(slots[0]["env"], "-")
        self.assertEqual(slots[5]["env"], "dtype=s8:l2_frac=0.65")
        self.assertTrue(slots[1]["env"].startswith("phase=decode,dtype=s8,act=silu,e=64,topk=6,h=1536,i=512,"
                                                   "threads=32:"))
        for s in slots[1:]:
            self.assertEqual(C.parse_config(s["env"])[1], [])

    def test_probes_first_then_the_built_in_around_the_candidates_reversed_on_odd_repeats(self):
        man = manifest()
        runs = man["runs"]
        kinds = [r["kind"] for r in runs]
        n_probe = kinds.count("probe")
        self.assertEqual(n_probe, 6 + 4)
        self.assertEqual(kinds, ["probe"] * n_probe + ["timed"] * (len(runs) - n_probe))
        order = [(r["pid"], r["slot"], r["repeat"]) for r in runs if r["kind"] == "timed"]
        d, p = DECODE.pid, PROMPT.pid
        want = ([(d, j, 0) for j in [0, 1, 2, 3, 4, 5, 0]] + [(p, j, 0) for j in [0, 1, 2, 3, 0]] +
                [(d, j, 1) for j in [0, 5, 4, 3, 2, 1, 0]] + [(p, j, 1) for j in [0, 3, 2, 1, 0]])
        self.assertEqual(order, want)
        probe = runs[0]["argv"]
        self.assertEqual(probe[probe.index("--layers"):probe.index("--name")],
                         ["--layers", "1", "--iters", "1", "--warmup", "0", "--check", "1"])
        timed = runs[n_probe]["argv"]
        self.assertEqual(timed[timed.index("--layers"):timed.index("--name")],
                         ["--layers", "1", "--iters", "5", "--warmup", "1", "--check", "0"])
        self.assertEqual(timed[timed.index("--name") + 1], "r001_s8_tiny." + runs[n_probe]["id"])
        self.assertEqual(len({r["id"] for r in runs}), len(runs))

    def test_a_session_holds_one_dtype_shape_and_team(self):
        with self.assertRaises(ValueError):
            SE.build_manifest("x", "search", 1, [DECODE, problem(dtype="bf16")], {}, ["r"], PARAMS)
        with self.assertRaises(ValueError):
            SE.build_manifest("x", "search", 1, [DECODE, problem(threads=16)], {}, ["r"], PARAMS)


class TestRunPasses(TempDirCase):
    def test_auto_passes_reach_a_call_budget_per_phase(self):
        # 200 profiled medoids over 64 layers: 12800 calls a pass, so the floor of 3 passes and one warm-up.
        path = self.path("decode_bs8_fused_profiled.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# a header\n" + "".join("3, 2:1:1, 2048, 1024  # freq=%d\n" % (k + 1) for k in range(200)))
        prof = problem(routing="profiled:" + path, routings=0)
        self.assertEqual(SE.pass_routings(prof), 200)
        self.assertEqual(SE.run_passes(prof, 64), (3, 1))
        # 8 zipf draws over 64 layers, 512 calls a pass: the cap of 30 passes, and 3 warm-ups.
        self.assertEqual(SE.run_passes(problem(routings=8), 64), (30, 3))
        # Prompt calls take a tenth of the calls: 2000 over 512 a pass.
        self.assertEqual(SE.run_passes(problem(phase="prompt", tokens=512, routings=8), 64), (4, 3))
        # Counts given stand; a missing file or no draws count one routing.
        self.assertEqual(SE.run_passes(prof, 64, 5, 0), (5, 0))
        self.assertEqual(SE.pass_routings(problem(routing="profiled:" + self.path("none.txt"), routings=0)), 1)
        self.assertEqual(SE.pass_routings(problem(routings=0)), 1)

    def test_a_manifest_resolves_auto_per_problem(self):
        man = manifest(params={"iters": "auto", "warmup": "auto", "layers": 64})
        args = {}
        for r in man["runs"]:
            if r["kind"] == "timed":
                a = r["argv"]
                args[r["pid"]] = (a[a.index("--iters") + 1], a[a.index("--warmup") + 1])
        self.assertEqual(args, {DECODE.pid: ("30", "3"), PROMPT.pid: ("4", "3")})
        self.assertEqual(man["passes"][PROMPT.pid], {"iters": 4, "warmup": 3})
        self.assertEqual((man["iters"], man["warmup"]), ("auto", "auto"))


class TestScript(TempDirCase):
    def write(self, name="s", **kw):
        sdir = self.path(name)
        SE.write_session(sdir, manifest(**kw))
        return sdir

    def test_the_script_is_valid_bash_and_a_session_is_written_once(self):
        sdir = self.write()
        r = subprocess.run(["bash", "-n", os.path.join(sdir, SE.SCRIPT)], stderr=subprocess.PIPE,
                           universal_newlines=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        text = read(os.path.join(sdir, SE.SCRIPT))
        for want in ("OMP_PROC_BIND=close OMP_PLACES=cores", "ZENDNNL_GRP_MATMUL_ALGO=4", "grep '^ZENDNNL_'",
                     "ZENDNNL_API_LOG_LEVEL", C.ENV, 'tee -a "$S/session.log"'):
            self.assertIn(want, text)
        with self.assertRaises(FileExistsError):
            SE.write_session(sdir, manifest())

    def test_the_awk_signature_is_the_tuner_s(self):
        plan = self.path("p.plan")
        cases = [
            [line(units=10, shared=1), line(prefix=False, units=12, sweep=0, shared=0)],
            [line(sweep=1, shared=0, chunk13=320), line(sweep=1, shared=0, chunk13=352)],
            [line(cfg="units=3,share_chunks=8", source="env")],
            [line(units=7) + " trailing=x"],
            [],
        ]
        for lines in cases:
            with open(plan, "w") as f:
                f.write("".join(x + "\n" for x in ["CONFIG name=x"] + lines + ["RESULT name=x median_us=1"]))
            got = subprocess.run(["awk", "-v", "x=cost_wei_mult=16,l2_frac=0.8", "-v", "hl=off", "-v", "sms=4",
                                  SE.SIGNATURE_AWK, plan], stdout=subprocess.PIPE, universal_newlines=True).stdout
            want = PL.signature(PL.plan_lines("\n".join(lines)), "cost_wei_mult=16,l2_frac=0.8", "off", "4")
            self.assertEqual(got.rstrip("\n"), want)

    def test_bash_and_in_process_runs_agree_and_skip_twins(self):
        a, b = self.write("bash"), self.write("inproc")
        r = run_bash(a)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        synthetic.run_session(b, SYNTH_ENV)
        for sub in ("out", "probe"):
            names = sorted(os.listdir(os.path.join(a, sub)))
            self.assertEqual(names, sorted(os.listdir(os.path.join(b, sub))))
            for n in names:
                self.assertTrue(filecmp.cmp(os.path.join(a, sub, n), os.path.join(b, sub, n), shallow=False),
                                "%s/%s" % (sub, n))
        same = SE.read_same(a)
        self.assertEqual(same, SE.read_same(b))
        d, p = DECODE.pid, PROMPT.pid
        self.assertEqual(same.get((d, 2)), 0)
        self.assertEqual(same.get((d, 4)), 3)
        self.assertEqual(same.get((p, 2)), 0)
        self.assertNotIn((d, 1), same)
        self.assertNotIn((d, 5), same)
        timed = [n for n in os.listdir(os.path.join(a, "out")) if n.startswith("t") and n.endswith(".txt")]
        self.assertEqual(len(timed), sum(r["kind"] == "timed" and (r["pid"], r["slot"]) not in same
                                         for r in manifest()["runs"]))
        self.assertIn("skip ", read(os.path.join(a, "session.log")))

    def test_a_probe_that_fails_after_its_plan_lines_stands_for_no_twin(self):
        # heavy_light changes no decode plan, so slots 1 and 2 plan alike; slot 1's runs fail after their plan lines.
        cands = {DECODE.pid: [{"units": 3, "heavy_light": "off"}, {"units": 3}], PROMPT.pid: []}
        env = dict(SYNTH_ENV, GMT_SYNTH_CRASH="heavy_light=off")
        a, b = self.write("bash", cands=cands), self.write("inproc", cands=cands)
        self.assertEqual(run_bash(a, env).returncode, 0)
        synthetic.run_session(b, env)
        for sdir in (a, b):
            self.assertEqual(SE.read_same(sdir), {}, sdir)
            recs = SE.collect(sdir)
            probes = {x["slot"]: x for x in recs if x["kind"] == "probe" and x["pid"] == DECODE.pid}
            self.assertEqual((probes[0]["status"], probes[2]["status"]), ("applied", "applied"))
            self.assertEqual(probes[1]["status"], "failed")
            self.assertEqual(probes[1]["sig"], probes[2]["sig"])
            self.assertTrue(any(x["kind"] == "timed" and x["slot"] == 2 and x["status"] == "ok" for x in recs))

    def test_a_probe_without_an_output_hash_is_not_good(self):
        sdir = self.write(cands={DECODE.pid: [{"units": 3}], PROMPT.pid: []})
        synthetic.run_session(sdir, SYNTH_ENV)
        man = SE.load_manifest(sdir)
        probe = next(r["id"] for r in man["runs"] if r["kind"] == "probe" and r["slot"] == 1)
        out = os.path.join(sdir, "out", probe + ".txt")
        text = read(out)
        with open(out, "w") as f:
            f.write("".join(x for x in text.splitlines(True) if not x.startswith("CHECK ")))
        probes = {x["slot"]: x for x in SE.collect(sdir) if x["kind"] == "probe" and x["pid"] == DECODE.pid}
        self.assertEqual(probes[0]["status"], "applied")
        self.assertEqual(probes[1]["status"], "failed")
        self.assertIn("CHECK hash", probes[1]["reason"])

    def test_without_dedup_every_run_happens(self):
        sdir = self.write(params={"dedup": False})
        synthetic.run_session(sdir, SYNTH_ENV)
        self.assertEqual(SE.read_same(sdir), {})
        self.assertEqual(sum(n.endswith(".txt") for n in os.listdir(os.path.join(sdir, "out"))),
                         len(manifest()["runs"]))

    def test_the_caller_s_zendnnl_variables_do_not_reach_a_run(self):
        sdir = self.write(cands={DECODE.pid: [{"units": 3}], PROMPT.pid: []})
        r = run_bash(sdir, {"ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG": "units=5",
                            "ZENDNNL_API_LOG_LEVEL": "4", "ZENDNNL_GRP_MATMUL_ALGO": "1"})
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        recs = SE.collect(sdir)
        probes = {(x["pid"], x["slot"]): x for x in recs if x["kind"] == "probe"}
        self.assertEqual(probes[(DECODE.pid, 0)]["status"], "applied")
        self.assertEqual(probes[(DECODE.pid, 1)]["status"], "applied")
        self.assertTrue(all(x["status"] == "ok" for x in recs if x["kind"] == "timed"))
        timed_out = read(os.path.join(sdir, "out", "t0001.txt"))
        self.assertNotIn(PL.TAG, timed_out)
        again = run_bash(sdir)
        self.assertEqual(again.returncode, 1)
        self.assertIn("already ran", again.stdout)

    def test_the_replay_command_can_be_replaced_at_run_time(self):
        sdir = self.write(cands={DECODE.pid: [], PROMPT.pid: []})
        fake = self.path("fake_replay.sh")
        with open(fake, "w") as f:
            f.write("#!/bin/bash\necho \"ERROR name=fake status=7 what=fake replay $*\"\nexit 3\n")
        os.chmod(fake, 0o755)
        r = run_bash(sdir, {"GMT_REPLAY": fake})
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        self.assertEqual(read(os.path.join(sdir, "out", "p0001.rc")).strip(), "3")
        shutil.rmtree(os.path.join(sdir, "out"))


if __name__ == "__main__":
    unittest.main()
