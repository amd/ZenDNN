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
"""A synthetic campaign through the CLI: problems -> space -> search rounds (session scripts, run in process as
run.sh would, see test_session) -> collect -> confirm -> export -> check."""

import json
import os
import subprocess
import unittest

from grp_matmul_tuning import config as C
from grp_matmul_tuning import problems as PR
from grp_matmul_tuning.tests.helpers import REPLAY, TempDirCase, read, run_inprocess, tune_cli


@unittest.skipUnless(os.path.isdir(PR.INPUTS), "no benchdnn moe_fused inputs")
class TestCampaign(TempDirCase):
    def cli(self, *argv):
        rc, out = tune_cli(*argv)
        self.assertEqual(rc, 0, out)
        return out

    def test_a_synthetic_campaign_end_to_end(self):
        w = self.path("w")
        out = self.cli("problems", "-w", w, "--threads", "32", "--models", "granite_h_tiny,mixtral", "--dtypes", "s8",
                       "--replay", REPLAY)
        self.assertIn("8 problems", out)
        out = self.cli("space", "-w", w, "--problem", "mixtral.s8.decode.bs8")
        self.assertIn("26 one-setting candidates", out)
        stages = []
        for _ in range(6):
            out = self.cli("search", "-w", w, "--repeats", "2")
            if "nothing left to time" in out:
                break
            stages.append(out.splitlines()[0])
            for s in [x.split()[0] for x in out.splitlines() if x.strip().endswith("timed runs)")]:
                r = subprocess.run(["bash", "-n", s], stderr=subprocess.PIPE, universal_newlines=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            self.assertGreater(run_inprocess(w), 0)
            out = self.cli("collect", "-w", w)
            self.assertNotIn("differ from the tuner's", out)
        self.assertTrue(stages[0].startswith("round 1: grid: 188 candidates over 8 problems"), stages)
        self.assertTrue(any("pairs" in s for s in stages), stages)

        out = self.cli("status", "-w", w)
        self.assertIn("granite_h_tiny.s8.decode.bs8", out)
        self.assertIn("machine (the library's view in the probes): synthetic l2=1024K l3_cores=8", out)
        out = self.cli("summarize", "-w", w, "--problem", "granite_h_tiny.s8.decode.bs8")
        self.assertIn("same plan as built-in", out)

        out = self.cli("confirm", "-w", w)
        self.assertIn("winner s8.plan", out)
        run_inprocess(w)
        self.cli("collect", "-w", w)
        out = self.cli("status", "-w", w, "--stage", "confirm")
        self.assertIn("8 with confirm results", out)

        tuning = self.path("tuning.json")
        out = self.cli("export", "-w", w, "-o", tuning, "--hw", "l2_kib=1024", "--hw", "l3_cores=8",
                       "--hw", "isa=avx512bf16")
        doc = json.loads(read(tuning))
        entries = {e["id"]: e for e in doc["entries"]}
        tiny, mix = "s8.decode.e64.h1536.i512.k6.silu.t32", "s8.decode.e8.h4096.i14336.k2.silu.t32"
        # Decode timed at 8 and 32 tokens: an entry per tokens range, split at their geometric midpoint.
        self.assertEqual(sorted(e for e in entries if e.startswith(tiny)), [tiny + ".tok-16", tiny + ".tok17-"])
        self.assertEqual(entries[tiny + ".tok-16"]["match"]["tokens"], {"min": 1, "max": 16})
        self.assertEqual(entries[tiny + ".tok17-"]["match"]["tokens"], {"min": 17, "max": C.MAX_COUNT})
        # The synthetic model's planted optima: 3 units per thread for 64 experts, 4 for 8, l2_frac 0.65 for s8.
        for r in (".tok-16", ".tok17-"):
            self.assertEqual(entries[tiny + r]["config"]["units"], 3)
            self.assertEqual(entries[mix + r]["config"]["units"], 4)
        self.assertEqual(entries["s8.plan"], {"id": "s8.plan", "match": {"dtype": "s8", "api": "routed"},
                                              "config": {"l2_frac": 0.65, "subtile_rows": 16, "u8_src": "auto"}})
        self.assertEqual(doc["entries"][-1]["id"], "s8.plan")
        # The probes' hardware line, with the items given in place of its own.
        self.assertEqual(doc["hardware"], {"l1d_kib": 48, "l2_kib": 1024, "l3_kib": 32768, "l3_cores": 8,
                                           "isa": "avx512bf16"})
        self.assertEqual(doc["meta"]["campaign"]["workdir"], os.path.basename(w))
        rc, bad = tune_cli("export", "-w", w, "-o", self.path("other.json"), "--hw", "l3_cores=12")
        self.assertEqual(rc, 1)
        self.assertIn("does not hold on the machine the probes ran on: l3_cores is 8", bad)
        meta = doc["meta"]["entries"][tiny + ".tok-16"]
        self.assertTrue(meta["confirmed"])
        self.assertEqual(sorted(meta["problems"]), ["granite_h_tiny.s8.decode.bs8"])
        p = meta["problems"]["granite_h_tiny.s8.decode.bs8"]
        self.assertLess(p["ratio"], 0.98)
        self.assertLess(p["confirm_ratio"], 0.98)
        self.assertEqual(len(p["signature"]), 16)
        self.assertNotEqual(p["signature"], p["builtin_signature"])
        env = read(self.path("tuning.env")).strip()
        self.assertIn(env, out)
        self.assertTrue(env.endswith("dtype=s8,api=routed:l2_frac=0.65,subtile_rows=16,u8_src=auto"))

        out = self.cli("check", tuning, "-w", w)
        self.assertIn("0 error(s), 0 warning(s)", out)
        rows = {line.split()[0]: line for line in out.splitlines() if line.startswith(("granite", "mixtral"))}
        self.assertEqual(len(rows), 8)
        self.assertIn("call %s.tok-16, plan s8.plan" % tiny, rows["granite_h_tiny.s8.decode.bs8"])
        self.assertIn("call %s.tok17-, plan s8.plan" % tiny, rows["granite_h_tiny.s8.decode.bs32"])
        self.assertIn("plan s8.plan", rows["mixtral.s8.prompt.bs8"])

        out = self.cli("session", "-w", w, "--problem", "granite_h_tiny.s8.decode.bs8", "--config", "units=3",
                       "--config", "units=3,share_chunks=8")
        self.assertIn("a001_s8_granite_h_tiny/run.sh", out)


if __name__ == "__main__":
    unittest.main()
