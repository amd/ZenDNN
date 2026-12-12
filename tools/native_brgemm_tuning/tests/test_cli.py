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
"""tune.py end to end on the host: a synthetic campaign, and a replay dry run."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import HAVE_NUMPY, HW, MACHINE, SCHEMA, strict_json  # noqa: E402

from native_brgemm_tuning import export as E  # noqa: E402
from native_brgemm_tuning import tune  # noqa: E402

SHAPES = "model\tname\tN\tK\twei\tcalls\tm_lo\tm_hi\n" + "".join(
    "m%d\tw%d\t%d\t%d\t%s\t100\t1\t4096\n" % (i, i, n, k, w)
    for i, (n, k, w) in enumerate([(4096, 4096, "bf16"), (6144, 4096, "bf16"), (14336, 4096, "s8"),
                                   (4096, 14336, "s8"), (262144, 4096, "bf16")]))


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = tune.main([str(a) for a in argv])
    return rc, out.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nbt_cli_")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.shapes = os.path.join(self.tmp, "shapes.tsv")
        with open(self.shapes, "w") as f:
            f.write(SHAPES.replace("w4\t", "lm_head\t"))

    def test_synthetic_campaign(self):
        wd = os.path.join(self.tmp, "syn")
        rc, out = run("init", "--workdir", wd, "--shapes", self.shapes, "--m-classes", "1,2-16:8/16,129-512:256",
                      "--threads", 32, "--backend", "synthetic", "--noise", "0.002")
        self.assertEqual(rc, 0)
        self.assertIn("16 problems", out)  # lm_head left out
        strategy = "guided" if HAVE_NUMPY else "random"
        self.assertEqual(run("search", "--workdir", wd, "--strategy", strategy, "--budget", 12, "--batch", 6)[0], 0)
        self.assertEqual(run("confirm", "--workdir", wd)[0], 0)
        out_file = os.path.join(wd, "tuning.json")
        rc, out = run("export", "--workdir", wd, "-o", out_file, "--rules", "tree" if HAVE_NUMPY else "none",
                      "--min-leaf", 2)
        self.assertEqual(rc, 0, out)
        with open(out_file) as f:
            doc = json.load(f)
        self.assertEqual(E.validate_doc(doc, SCHEMA)[0], [])
        self.assertEqual(doc["version"], 2)
        # The machine's fields and the cores of the team (a synthetic campaign's: a core a thread), so the
        # entries apply only where they were measured.
        self.assertEqual(doc["hardware"], dict(E.hardware_block(SCHEMA), cores={"min": 32}))
        for extra, cores in ((["--no-cores"], None), (["--hw-set", "cores=64-"], {"min": 64}),
                             (["--hw-keys", "l3_cores,cores"], HW["cores"])):
            other = os.path.join(wd, "cores.json")
            self.assertEqual(run("export", "--workdir", wd, "-o", other, "--rules", "none", *extra)[0], 0, extra)
            with open(other) as f:
                self.assertEqual(json.load(f)["hardware"].get("cores"), cores, extra)
        with open(os.path.join(wd, "export_report.json")) as f:
            report = json.load(f)
        self.assertEqual(report["entries"], len(doc.get("entries", [])))
        rc, out = run("check", out_file, "--workdir", wd)
        self.assertEqual(rc, 0)
        self.assertEqual(len(out.strip().splitlines()), 16)
        self.assertEqual(run("status", "--workdir", wd)[0], 0)
        # The synthetic backend runs nothing on a pod: verify says so and points to check.
        with self.assertRaises(SystemExit) as cm:
            run("verify", out_file, "--workdir", wd)
        self.assertIn("the synthetic backend runs nothing there (tune.py check", str(cm.exception))
        # A widened block, and one for another model.
        wide_file, other_file = (os.path.join(wd, n) for n in ("wide.json", "other.json"))
        lo = HW["model"] - HW["model"] % 16
        self.assertEqual(run("export", "--workdir", wd, "-o", wide_file, "--rules", "none", "--hw-keys",
                             "family,model,l3_cores,smt", "--hw-set", "model=%d-%d" % (lo, lo + 15),
                             "--hw-set", "l3_cores=8|16")[0], 0)
        with open(wide_file) as f:
            self.assertEqual(json.load(f)["hardware"],
                             {"family": HW["family"], "model": {"min": lo, "max": lo + 15}, "l3_cores": [8, 16],
                              "smt": HW["smt"], "cores": {"min": 32}})
        self.assertEqual(run("export", "--workdir", wd, "-o", other_file, "--rules", "none", "--hw-set",
                             "model=%d" % (HW["model"] + 1))[0], 0)
        rc, out = run("check", other_file, "--workdir", wd)
        self.assertIn("hardware key model does not hold on this machine (%d)" % HW["model"], out)
        self.assertEqual(out.count("hardware mismatch"), 16)
        for bad in (["--format-version", 1], ["--hw-set", "model=x"],
                    ["--hw-keys", "frequency"], ["--hw-match", "signature"]):
            with self.assertRaises(SystemExit):
                run("export", "--workdir", wd, "-o", os.path.join(wd, "bad.json"), "--rules", "none", *bad)
        # Merge: the entries of two files of one hardware block, one file again.
        table_file = os.path.join(wd, "table.json")
        self.assertEqual(run("export", "--workdir", wd, "-o", table_file, "--rules", "none")[0], 0)
        with open(table_file) as f:
            table = json.load(f)
        entries = table.get("entries", [])
        self.assertGreater(len(entries), 1)
        parts = []
        for i, chunk in enumerate((entries[::2], entries[1::2])):
            parts.append(os.path.join(wd, "part%d.json" % i))
            with open(parts[-1], "w") as f:
                json.dump(dict(table, entries=chunk), f)
        merged = os.path.join(wd, "merged.json")
        rc, out = run("merge", "-o", merged, *parts)
        self.assertEqual(rc, 0, out)
        with open(merged) as f:
            doc = json.load(f)
        self.assertEqual(doc["entries"], entries)
        self.assertEqual((doc["hardware"], [m["entries"] for m in doc["meta"]["merged"]]),
                         (table["hardware"], [len(entries[::2]), len(entries[1::2])]))
        self.assertEqual(E.validate_doc(doc, SCHEMA)[0], [])
        # The plans the inputs name, once; the inputs by file name, without their plans.
        self.assertEqual(doc["meta"]["plans"], table["meta"]["plans"])
        self.assertEqual([(m["file"], "plans" in m["meta"]) for m in doc["meta"]["merged"]],
                         [("part0.json", False), ("part1.json", False)])
        other = [dict(pl, plan=dict(pl["plan"], nr="16")) for pl in table["meta"]["plans"]]
        with self.assertRaises(ValueError):
            E.merge_docs([("a", dict(table, entries=entries[::2])),
                          ("b", dict(table, entries=entries[1::2], meta=dict(table["meta"], plans=other)))])
        for bad in ([parts[0], parts[0]], [parts[0], wide_file], [parts[0], out_file]):
            with self.assertRaises(SystemExit):
                run("merge", "-o", os.path.join(wd, "bad.json"), *bad)
        moved = dict(entries[0], id="moved")
        self.assertFalse(E._overlap(dict(moved["match"], n=moved["match"]["n"] + 32), moved["match"]))
        with self.assertRaises(ValueError):
            E.merge_docs([("a", dict(table, entries=[entries[0]])), ("b", dict(table, entries=[moved]))])

    def test_synthetic_campaigns_of_other_teams(self):
        # Campaigns of 7 and 24 threads end to end: their entries and rules hold on their own team only, their
        # files on machines of at least the team's cores, check names the team, and merge takes the tables of
        # both once they leave the cores out.
        from native_brgemm_tuning.problems import Problem, rule_features
        from native_brgemm_tuning.rules import eval_rules

        tables, any_cores = [], []
        for t in (7, 24):
            wd = os.path.join(self.tmp, "t%d" % t)
            rc, out = run("init", "--workdir", wd, "--shapes", self.shapes, "--threads", t, "--dtypes", "bf16,s8",
                          "--m-classes", "2-16:8/16,129-512:256/512", "--backend", "synthetic", "--noise", "0.002")
            self.assertEqual(rc, 0, out)
            for argv in (["search", "--strategy", "grid", "--max-keys", 1, "--budget", 6, "--batch", 6], ["confirm"]):
                self.assertEqual(run(argv[0], "--workdir", wd, *argv[1:])[0], 0, argv)
            for name, rules, extra in (("table", "none", []), ("tree", "tree" if HAVE_NUMPY else "none", []),
                                       ("any_cores", "none", ["--no-cores"])):
                rc, out = run("export", "--workdir", wd, "-o", os.path.join(wd, name + ".json"), "--rules", rules,
                              "--min-leaf", 2, *extra)
                self.assertEqual(rc, 0, out)
            with open(os.path.join(wd, "tree.json")) as f:
                doc = json.load(f)
            self.assertTrue(doc.get("entries"), t)
            self.assertEqual({e["match"]["threads"] for e in doc["entries"]}, {t})
            self.assertEqual(doc["hardware"]["cores"], {"min": t})
            with open(os.path.join(wd, "campaign.json")) as f:
                probs = [Problem.from_dict(d) for d in json.load(f)["problems"]]
            for p in probs if doc.get("rules") else []:
                for other in (t - 1, t + 1, 32):
                    q = Problem.from_dict(dict(p.to_dict(), threads=other))
                    self.assertIn(eval_rules(doc["rules"], rule_features(q, SCHEMA.uarch, SCHEMA.hw)), ({}, None))
            rc, out = run("check", os.path.join(wd, "tree.json"), "--workdir", wd)
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(out.strip().splitlines()), len(probs))
            self.assertTrue(all(" threads=%d: " % t in line for line in out.strip().splitlines()))
            tables.append(os.path.join(wd, "table.json"))
            any_cores.append(os.path.join(wd, "any_cores.json"))
        merged = os.path.join(self.tmp, "merged.json")
        with self.assertRaises(SystemExit) as cm:
            run("merge", "-o", merged, *tables)
        self.assertIn("has another hardware block", str(cm.exception))
        self.assertEqual(run("merge", "-o", merged, *any_cores)[0], 0)
        with open(merged) as f:
            self.assertEqual({e["match"]["threads"] for e in json.load(f)["entries"]}, {7, 24})

    def test_no_command_takes_a_team_it_was_not_given(self):
        # init needs its team; space, check and problems take a problem's threads=, else --threads, and refuse
        # a problem of neither; check and space name each problem's team.
        with self.assertRaises(SystemExit):
            run("init", "--workdir", os.path.join(self.tmp, "t"), "--shapes", self.shapes, "--backend", "synthetic")
        text = "dtype=s8,m=64,n=4096,k=4096"
        path = os.path.join(self.tmp, "empty.json")
        with open(path, "wb") as f:
            f.write(E.file_bytes(E.build_doc([], None, SCHEMA)))
        for argv in (["space", "--problem", text], ["problems", "--problem", text],
                     ["problems", "--shapes", self.shapes], ["check", path, "--problem", text]):
            with self.assertRaises(SystemExit, msg=argv) as cm:
                run(*argv)
            self.assertIn("--threads", str(cm.exception), argv)
        rc, out = run("space", "--problem", text, "--threads", 7)
        self.assertEqual(rc, 0, out)
        self.assertIn("problem s8 M=64 N=4096 K=4096 threads=7", out)
        rc, out = run("space", "--problem", text + ",threads=24", "--threads", 7)
        self.assertIn("problem s8 M=64 N=4096 K=4096 threads=24", out)
        self.assertIn("threads=7,", run("problems", "--problem", text, "--threads", 7)[1])
        rc, out = run("check", path, "--problem", text, "--problem", text + ",threads=24", "--threads", 7)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.splitlines(), ["s8 M=64 N=4096 K=4096 threads=7: built-in -> -",
                                            "s8 M=64 N=4096 K=4096 threads=24: built-in -> -"])

    def test_no_command_takes_a_k_of_part_of_a_block(self):
        # A GGML weight's K is whole blocks of its format, a Q4_K weight's of 256 values (eight of its groups of
        # 32): every source of problems refuses another K, naming the source, and takes a K of whole blocks.
        bad, good = ("dtype=q4_k,m=8,n=4096,k=%d,threads=32" % k for k in (4096 + 128, 4096))
        why = "a q4_k weight takes a K of whole blocks of 256 values, not K=4224"
        shapes, listed, wd = (os.path.join(self.tmp, n) for n in ("q4_k.tsv", "q4_k.json", "q4_k"))
        with open(shapes, "w") as f:
            f.write("model\tname\tN\tK\twei\tcalls\tm_lo\tm_hi\nm\tdown\t4096\t4224\tq4_k\t100\t8\t8\n")
        with open(listed, "w") as f:
            json.dump([{"dtype": "q4_k", "m": 8, "n": 4096, "k": 4224, "threads": 32}], f)
        for argv, source in ((["problems", "--problem", bad], "--problem"), (["space", "--problem", bad], "--problem"),
                             (["problems", "--shapes", shapes, "--threads", 32], shapes),
                             (["problems", "--problems-file", listed], listed),
                             (["init", "--workdir", wd, "--shapes", shapes, "--threads", 32, "--backend", "synthetic"],
                              shapes)):
            with self.assertRaises(SystemExit, msg=argv) as cm:
                run(*argv)
            self.assertEqual(str(cm.exception), "%s: %s" % (source, why), argv)
        self.assertEqual(run("problems", "--problem", good)[0], 0)
        rc, out = run("init", "--workdir", wd, "--problem", good, "--threads", 32, "--backend", "synthetic")
        self.assertEqual(rc, 0, out)
        # Every command of a campaign that holds such a problem refuses it, naming the campaign.
        path = os.path.join(wd, tune.CAMPAIGN)
        with open(path) as f:
            camp = json.load(f)
        camp["problems"][0]["k"] = 4224
        with open(path, "w") as f:
            json.dump(camp, f)
        with self.assertRaises(SystemExit) as cm:
            run("status", "--workdir", wd)
        self.assertEqual(str(cm.exception), "%s: %s" % (path, why))

    def test_a_team_or_pack_below_one_is_refused_as_a_flag(self):
        # --threads and --pack-nr below 1 are refused when the arguments are parsed, naming the flag rather than
        # the shapes whose problems they would reach.
        for flags in (["--threads", 0], ["--threads", -4], ["--threads", 32, "--pack-nr", 0]):
            err = io.StringIO()
            with self.assertRaises(SystemExit, msg=flags) as cm, contextlib.redirect_stderr(err):
                run("problems", "--shapes", self.shapes, *flags)
            self.assertEqual(cm.exception.code, 2, flags)
            self.assertIn("argument %s: must be at least 1, not %d" % (flags[-2], flags[-1]), err.getvalue(), flags)
            self.assertNotIn(self.shapes, err.getvalue(), flags)
        for argv in (["space", "--problem", "dtype=s8,m=8,n=4096,k=4096", "--threads", 0],
                     ["check", os.path.join(self.tmp, "none.json"), "--threads", 0]):
            with self.assertRaises(SystemExit, msg=argv) as cm, contextlib.redirect_stderr(io.StringIO()):
                run(*argv)
            self.assertEqual(cm.exception.code, 2, argv)

    def test_check_plans_a_model_file_under_the_explicit_items(self):
        # The explicit items (--uarch, or the campaign's uarch) win over a version 3 file's model, as the
        # library takes the items of ZENDNNL_MATMUL_NATIVE_UARCH over the file's.
        from op_perf_utility.common.ceilings import Ceilings
        from op_perf_utility.matmul.calibrate import calibrate
        from op_perf_utility.tests.helpers import example_doc

        model = calibrate(Ceilings(example_doc())).uarch_override()
        block = E.model_block(model)
        path = os.path.join(self.tmp, "machine.json")
        with open(path, "wb") as f:
            f.write(E.file_bytes(E.build_doc([], None, SCHEMA, model=model)))
        explicit = "int8_ipc=%r" % (block["int8_ipc"] / 2)
        wd = os.path.join(self.tmp, "explicit")
        self.assertEqual(run("init", "--workdir", wd, "--shapes", self.shapes, "--dtypes", "s8", "--m-classes", "8",
                             "--threads", 32, "--backend", "synthetic", "--uarch", explicit)[0], 0)
        seen = []
        real = tune.resolve

        def spy(p, conf, uarch, schema):
            seen.append(uarch)
            return real(p, conf, uarch, schema)

        for where in (["--uarch", explicit, "--problem", "dtype=s8,m=8,n=4096,k=4096,threads=32"], ["--workdir", wd]):
            seen.clear()
            with unittest.mock.patch.object(tune, "resolve", spy):
                rc, out = run("check", path, *where)
            self.assertEqual(rc, 0, out)
            self.assertTrue(seen, where)
            for u in seen:
                self.assertEqual(u.dot_of("int8").ipc, block["int8_ipc"] / 2, where)
                self.assertEqual((u.dot_of("bf16").ipc, u.mem_cycles, u.stream_cycles),
                                 (block["bf16_ipc"], block["mem_cycles"], block["stream_cycles"]), where)

    @unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
    def test_rules_of_one_shape_export_strict_json(self):
        # No fold can hold out the only shape, so the rules have no held-out ratio.
        shapes = os.path.join(self.tmp, "one.tsv")
        with open(shapes, "w") as f:
            f.write("\n".join(SHAPES.splitlines()[:2]) + "\n")
        wd = os.path.join(self.tmp, "one")
        self.assertEqual(run("init", "--threads", 32, "--workdir", wd, "--shapes", shapes, "--m-classes",
                             "2-16:4/8/16,129-512:256/512", "--backend", "synthetic", "--noise", "0.002")[0], 0)
        self.assertEqual(run("search", "--workdir", wd, "--strategy", "guided", "--budget", 12, "--batch", 6)[0], 0)
        self.assertEqual(run("confirm", "--workdir", wd)[0], 0)
        out_file = os.path.join(wd, "tuning.json")
        rc, out = run("export", "--workdir", wd, "-o", out_file, "--rules", "tree", "--min-leaf", 2)
        self.assertEqual(rc, 0, out)
        with open(out_file, encoding="utf-8") as f:
            doc = strict_json(f.read())
        self.assertEqual(doc["rules"]["kind"], "tree")
        held_out = doc["meta"]["rules_report"]["heldout"]
        self.assertEqual((held_out["shapes"], held_out["measured"], held_out["geomean_ratio"],
                          held_out["oracle_geomean_ratio"]), (1, 0, None, None))
        self.assertIn("rules held out: no measured problem (1 shapes in 1 folds), so no held-out ratio", out)
        self.assertEqual(E.validate_doc(doc, SCHEMA)[0], [])
        with open(os.path.join(wd, "export_report.json"), encoding="utf-8") as f:
            self.assertEqual(strict_json(f.read())["rules"]["heldout"], held_out)

    @unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
    def test_rules_of_a_block_of_other_l3_domains(self):
        # The family export of the README before confirm, on a bf16 campaign whose search won with domain_threads=4:
        # under the campaign's l3_cores the rules give it; under l3_cores 8|16, which the table refuses it for,
        # neither the tree nor the ordered rules do, and the export names what they left out.
        shapes = os.path.join(self.tmp, "decode.tsv")
        rows = ["m\tw%d\t%d\t%d\tbf16\t100\t2\t4096\n" % (i, n, k)
                for i, (n, k) in enumerate([(4096, 4096), (4096, 14336), (1024, 4096), (2048, 4096)])]
        with open(shapes, "w") as f:
            f.write(SHAPES.splitlines()[0] + "\n" + "".join(rows))
        wd = os.path.join(self.tmp, "dom")
        self.assertEqual(run("init", "--workdir", wd, "--shapes", shapes, "--threads", 32, "--dtypes", "bf16",
                             "--m-classes", "2-16:4/8/12/16", "--backend", "synthetic", "--noise", "0.002")[0], 0)
        self.assertEqual(run("search", "--workdir", wd, "--strategy", "grid", "--max-keys", 1, "--budget", 4,
                             "--batch", 4, "--keys", "domain_threads")[0], 0)

        def configs(rules):
            if rules.get("kind") == "ordered":
                return [r["config"] for r in rules["list"]]
            out, todo = [], [rules["root"]]
            while todo:
                n = todo.pop()
                if "feature" in n:
                    todo += [n["then"], n["else"]]
                else:
                    out.append(n["config"])
            return out

        for kind in ("tree", "ordered"):
            for block, pinned in (([], True), (["--hw-set", "l3_cores=8|16"], False)):
                out_file = os.path.join(wd, "%s.json" % kind)
                rc, out = run("export", "--workdir", wd, "-o", out_file, "--rules", kind, "--min-leaf", 2, *block)
                self.assertEqual(rc, 0, out)
                with open(out_file) as f:
                    doc = json.load(f)
                rules = doc.get("rules") or {"kind": "ordered", "list": []}
                self.assertEqual(any("domain_threads" in c for c in configs(rules)), pinned, (kind, block))
                self.assertEqual(doc["meta"]["rules_report"].get("left_out"), None if pinned else ["domain_threads=4"])
                self.assertEqual("rules: left out the winners that set domain_threads (domain_threads=4)" in out,
                                 not pinned, out)

    def test_search_overrides_and_exclude(self):
        wd = os.path.join(self.tmp, "ov")
        self.assertEqual(run("init", "--workdir", wd, "--shapes", self.shapes, "--m-classes", "1,2-16:8/16",
                             "--threads", 32, "--backend", "synthetic", "--noise", "0.001")[0], 0)
        rc, out = run("search", "--workdir", wd, "--strategy", "grid", "--max-keys", 1, "--budget", 3, "--batch", 3,
                      "--ms", 8, "--keys", "kc,int8_kc,nr", "--values", "kc=512|1024")
        self.assertEqual(rc, 0, out)
        with open(os.path.join(wd, "results.jsonl")) as f:
            recs = [json.loads(line) for line in f]
        texts = {r["text"] for r in recs if r["kind"] == "measure" and r["text"]}
        self.assertEqual({r["problem"]["m"] for r in recs}, {8})
        self.assertTrue(texts and all(t.split("=")[0] in ("kc", "int8_kc", "nr") for t in texts), texts)
        self.assertFalse({t for t in texts if t.startswith("kc=") and t not in ("kc=512", "kc=1024")})
        with open(os.path.join(wd, "campaign.json")) as f:
            self.assertIsNone(json.load(f)["keys"])
        self.assertEqual(run("confirm", "--workdir", wd, "--only-new")[0], 0)
        rc, out = run("confirm", "--workdir", wd, "--only-new", "--alone")
        self.assertIn("nothing to confirm", out)
        out_file = os.path.join(wd, "t.json")
        self.assertEqual(run("export", "--workdir", wd, "-o", out_file, "--rules", "none",
                             "--exclude", "bf16-n4096-k4096-m1-t32")[0], 0)

    def test_replay_dry_run(self):
        wd = os.path.join(self.tmp, "rp")
        with self.assertRaises(SystemExit) as cm:
            run("init", "--workdir", wd, "--shapes", self.shapes, "--threads", 32, "--backend", "replay",
                "--replay-bin", "/opt/replay")
        self.assertIn("a replay campaign needs its machine's schema", str(cm.exception))
        rc, out = run("init", "--workdir", wd, "--shapes", self.shapes, "--threads", 32, "--dtypes", "s8",
                      "--m-classes", "1,2-16:16", "--backend", "replay", "--replay-bin", "/opt/replay",
                      "--preload", "/opt/a.so:/opt/b.so", *MACHINE)
        self.assertEqual(rc, 0)
        with open(os.path.join(wd, "campaign.json")) as f:
            cold = json.load(f)["backend"]["cold_mb"]
        u = SCHEMA.uarch
        self.assertEqual(cold, 8.0 * u.l3_bytes * -(-32 // u.plan_domain) / 1e6)
        rc, out = run("search", "--workdir", wd, "--strategy", "grid", "--budget", 2, "--batch", 2)
        self.assertIn("sessions written, not launched", out)
        with self.assertRaises(SystemExit):
            run("search", "--workdir", wd, "--strategy", "grid", "--budget", 2, "--batch", 2)
        self.assertIn("no outputs yet", run("collect", "--workdir", wd)[1])
        rc, out = run("collect", "--workdir", wd, "--force")
        self.assertIn("probes not applied", out)
        rc, out = run("search", "--workdir", wd, "--strategy", "grid", "--budget", 2, "--batch", 2)
        self.assertIn("round 2", out)  # failed candidates are proposed again
        # The cores of the export's hardware block are those the team of each session with results ran on: a core
        # a thread where a session recorded no placement, half the team on two threads a core; sessions of two
        # counts give no one requirement, so the export asks for it.  s001_0 has results; s002_0 none until
        # collected.
        cores_file = os.path.join(self.tmp, "rp_cores.json")

        def place(sid, n):
            with open(os.path.join(wd, "sessions", sid, "placement.txt"), "w") as f:
                f.write("placement: threads=32 cpus=32 cores=%d team_cores=%d team_domains=4\n" % (n, n))

        def export(*extra):
            rc, out = run("export", "--workdir", wd, "-o", cores_file, "--rules", "none", "--no-confirm", *extra)
            self.assertEqual(rc, 0, out)
            with open(cores_file) as f:
                return json.load(f)["hardware"].get("cores"), out

        cores, out = export()
        self.assertEqual(cores, {"min": 32})
        self.assertIn("1 of the sessions recorded no placement: the hardware block counts a core a thread for them "
                      "(32)", out)
        self.assertNotIn("its threads sharing them", out)
        place("s001_0", 16)
        cores, out = export()
        # A minimum admits the team on a core a thread too, and the export says so.
        self.assertEqual(cores, {"min": 16})
        self.assertIn("the team ran on 16 cores, its threads sharing them: the minimum admits it as well where it has "
                      "a core a thread (--hw-set cores=16 for 16 cores alone)", out)
        self.assertEqual(export("--hw-set", "cores=16")[0], 16)
        run("collect", "--workdir", wd, "--force")
        for n in (None, 32):
            if n:
                place("s002_0", n)
            with self.assertRaises(SystemExit) as cm:
                export()
            self.assertIn("the sessions' teams ran on 16, 32 cores", str(cm.exception))
        place("s002_0", 16)
        self.assertEqual(export()[0], {"min": 16})
        place("s002_0", 32)
        self.assertEqual((export("--hw-set", "cores=32-")[0], export("--no-cores")[0]), ({"min": 32}, None))
        with self.assertRaises(SystemExit):
            run("init", "--threads", 32, "--workdir", wd, "--shapes", self.shapes, "--backend", "synthetic")
        # A campaign made without its machine's schema has no hardware block to export.
        with open(os.path.join(wd, "campaign.json")) as f:
            c = json.load(f)
        c["schema"] = None
        with open(os.path.join(wd, "campaign.json"), "w") as f:
            json.dump(c, f)
        out_file = os.path.join(self.tmp, "rp.json")
        with self.assertRaises(SystemExit) as cm:
            run("export", "--workdir", wd, "-o", out_file, "--rules", "none", "--no-confirm")
        self.assertIn("no schema of its machine", str(cm.exception))
        rc, out = run("export", "--workdir", wd, "-o", out_file, "--rules", "none", "--no-confirm",
                      "--hw-match", "none")
        self.assertEqual(rc, 0, out)
        with open(out_file) as f:
            self.assertNotIn("hardware", json.load(f))

    def test_the_cores_of_a_kept_calibration(self):
        # A kept calibration's model and values go into the file: the sessions that measured them count for its
        # cores as the search's do, and a calibration not kept does not.
        wd = os.path.join(self.tmp, "cal")
        self.assertEqual(run("init", "--workdir", wd, "--shapes", self.shapes, "--threads", 32, "--dtypes", "s8",
                             "--m-classes", "1,2-16:16", "--backend", "replay", "--replay-bin", "/opt/replay",
                             *MACHINE)[0], 0)
        for sid, n in (("s001_0", 32), ("c001_0", 16)):
            os.makedirs(os.path.join(wd, "sessions", sid))
            with open(os.path.join(wd, "sessions", sid, "placement.txt"), "w") as f:
                f.write("placement: threads=32 cpus=32 cores=%d team_cores=%d team_domains=4\n" % (n, n))
        records = [{"phase": "search", "session": "s001_0"}, {"phase": "calibrate", "session": "c001_0"}]
        self.assertEqual(tune._team_cores(tune.Campaign(wd), records), 32)
        with open(os.path.join(wd, "campaign.json")) as f:
            c = json.load(f)
        c["calibration"] = {"accepted": True}
        with open(os.path.join(wd, "campaign.json"), "w") as f:
            json.dump(c, f)
        with self.assertRaises(SystemExit) as cm:
            tune._team_cores(tune.Campaign(wd), records)
        self.assertIn("the sessions' teams ran on 16, 32 cores", str(cm.exception))

    def test_replay_memory_cap_at_the_timed_layers(self):
        # bf16 4096 x 4096 (33.6 MB) takes 8 layers (268 MB) of a 256 MB floor, 6144 x 4096 6 (302 MB).
        args = ["init", "--workdir", os.path.join(self.tmp, "cap"), "--shapes", self.shapes, "--dtypes", "bf16",
                "--threads", 32, "--m-classes", "1", "--backend", "replay", "--replay-bin", "/opt/replay",
                "--layers", 1, "--cold-mb", 256, *MACHINE]
        with self.assertRaises(SystemExit) as cm:
            run(*args, "--group-gb", 0.1)
        self.assertIn("cold_mb=256 MB", str(cm.exception))
        with self.assertRaises(SystemExit) as cm:
            run(*args, "--group-gb", 0.26)
        self.assertIn("allocates 0.268 GB of weights (8 layers), above group_gb 0.26", str(cm.exception))
        rc, out = run(*args, "--group-gb", 0.27)
        self.assertEqual(rc, 0, out)
        self.assertIn(": 1 problems (1 skipped)", out)
        self.assertIn("N=6144 K=4096: a timed process of this problem alone allocates 0.302 GB", out)

    def test_pod_backends_take_the_pack_width_of_the_library(self):
        for backend in (["--backend", "replay", "--replay-bin", "/opt/replay"],
                        ["--backend", "benchdnn", "--benchdnn", "/opt/benchdnn"]):
            with self.assertRaises(SystemExit) as cm:
                run("init", "--workdir", os.path.join(self.tmp, "p64"), "--shapes", self.shapes, "--dtypes", "bf16",
                    "--threads", 32, "--m-classes", "2-16:16", "--pack-nr", 64, *backend, *MACHINE)
            self.assertIn("pack_nr 64: the library's calls pack every weight in blocks of 32 columns",
                          str(cm.exception))
        rc, out = run("init", "--workdir", os.path.join(self.tmp, "p64"), "--shapes", self.shapes, "--dtypes", "bf16",
                      "--threads", 32, "--m-classes", "2-16:16", "--pack-nr", 64, "--backend", "synthetic")
        self.assertEqual(rc, 0, out)

    def test_benchdnn_keeps_the_problems_its_lines_run(self):
        shapes = os.path.join(self.tmp, "wei.tsv")
        with open(shapes, "w") as f:
            f.write("model\tname\tN\tK\twei\tcalls\tm_lo\tm_hi\n" + "".join(
                "m\t%s\t4096\t4096\t%s\t100\t1\t16\n" % (w, w) for w in ("bf16", "s8", "s4", "f16")))
        wd = os.path.join(self.tmp, "bd")
        rc, out = run("init", "--threads", 32, "--workdir", wd, "--shapes", shapes, "--m-classes", "1,2-16:16",
                      "--backend", "benchdnn", "--benchdnn", "/opt/benchdnn", *MACHINE)
        self.assertEqual(rc, 0, out)
        with open(os.path.join(wd, "campaign.json")) as f:
            self.assertEqual(sorted({p["dtype"] for p in json.load(f)["problems"]}), ["bf16", "s8"])
        self.assertIn(": 4 problems (4 skipped)", out)
        self.assertEqual(out.count("per-channel"), 4)

    def test_pods(self):
        wd = os.path.join(self.tmp, "pods")
        rc, out = run("init", "--threads", 32, "--workdir", wd, "--shapes", self.shapes, "--m-classes", "1,2-16:16",
                      "--backend", "replay", "--replay-bin", "/opt/replay", "--parallel", 3, "--pods", "pod-a,pod-b",
                      "--launcher", "/tools/run_one.sh --pod {pod} --cmd {dir} -- bash {script}", *MACHINE)
        self.assertEqual(rc, 0, out)
        with open(os.path.join(wd, "campaign.json")) as f:
            self.assertEqual(json.load(f)["pods"], ["pod-a", "pod-b"])
        rc, out = run("search", "--workdir", wd, "--strategy", "grid", "--budget", 1, "--batch", 1, "--pods", "pod-c",
                      "--dry-run")
        self.assertEqual([line.split()[2] for line in out.splitlines() if "/tools/run_one.sh" in line], ["pod-c"])


if __name__ == "__main__":
    unittest.main()
