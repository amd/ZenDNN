# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""Host tests of the native convolution tuner (no binaries): problems, candidates, export."""
import json
import os
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from native_conv_tuning import candidates, export, problems, schema  # noqa: E402
from native_conv_tuning.backends import benchdnn  # noqa: E402

SCHEMA = schema.load()


class TestProblems(unittest.TestCase):
    def test_line_round_trips(self):
        p = problems.parse_line("r50_02_x3, 16, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        self.assertEqual((p.oh, p.ow), (56, 56))
        self.assertEqual(problems.parse_line(p.line()).key(), p.key())

    def test_load_keeps_workloads_of_one_shape_and_other_post_ops(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.txt")
            with open(path, "w") as f:
                f.write("a_x3, 1, 64, 56, 56, 256, 1, 1, 1, 1, 0, 0, u8s8u8, sum_relu\n"
                        "b_x1, 1, 64, 56, 56, 256, 1, 1, 1, 1, 0, 0, u8s8u8, none\n"
                        "c_x1, 1, 64, 56, 56, 256, 1, 1, 1, 1, 0, 0, u8s8u8, none\n")
            loaded = problems.load(path)
        self.assertEqual([p.name for p in loaded], ["a_x3", "b_x1"])

    def test_types_outside_the_native_families_are_refused(self):
        with self.assertRaises(ValueError):
            problems.parse_line("x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, f32, relu")

    def test_unique_names_differ_across_types_and_keep_the_count(self):
        from native_conv_tuning import ab, search
        a = problems.parse_line("r50_00_x1, 1, 3, 224, 224, 64, 7, 7, 2, 2, 3, 3, u8s8u8, relu")
        b = problems.parse_line("r50_00_x1, 1, 3, 224, 224, 64, 7, 7, 2, 2, 3, 3, bf16, relu")
        names = [p.name for p in search._unique([a, b])]
        self.assertEqual(len(set(names)), 2)
        self.assertEqual([ab.count_of(n) for n in names], [1, 1])
        # The same layer at other batches, and twice in one batch.
        c = problems.parse_line("r50_00_x1, 16, 3, 224, 224, 64, 7, 7, 2, 2, 3, 3, u8s8u8, relu")
        names = [p.name for p in search._unique([a, c, a, b])]
        self.assertEqual(len(set(names)), 4)
        self.assertEqual([ab.count_of(n) for n in names], [1, 1, 1, 1])

    def test_match_holds_every_match_key(self):
        p = problems.parse_line("r50_00_x1, 1, 3, 224, 224, 64, 7, 7, 2, 2, 3, 3, u8s8u8, relu")
        m = p.match(32)
        self.assertEqual(set(m), set(schema.match_keys(SCHEMA)))
        self.assertEqual((m["oh"], m["ow"], m["family"], m["src"]), (112, 112, "int8", "u8"))


class TestCandidates(unittest.TestCase):
    def test_space_respects_the_problem(self):
        p = problems.parse_line("x_x1, 16, 64, 56, 56, 64, 1, 1, 1, 1, 0, 0, u8s8u8, relu")
        for c in candidates.space(p, 24, SCHEMA):
            self.assertEqual(24 % c["oc_threads"], 0)
            self.assertLessEqual(c["oc_threads"], 2)  # two blocks of 32 channels
            self.assertIn(c["mode"], ("gemm", "rows"))
            self.assertEqual(c["staged"], 0)
        p3 = problems.parse_line("y_x1, 16, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        modes = {(c["mode"], c["staged"]) for c in candidates.space(p3, 32, SCHEMA)}
        self.assertEqual(modes, {("rows", 0), ("rows", 1), ("flat", 1)})

    def test_tiles_and_groups_follow_the_problem(self):
        one = problems.parse_line("z_x1, 16, 64, 56, 56, 32, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        for c in candidates.space(one, 32, SCHEMA):
            self.assertEqual(c["nr"], 32)  # one block of 32 channels
        p = problems.parse_line("y_x1, 16, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        for c in candidates.space(p, 32, SCHEMA):
            self.assertLessEqual(c["mr"], 6 if c["nr"] == 64 else 12)
            if c["staged"] == 1 or c["mode"] != "rows":
                self.assertNotIn("row_group", c)
        flat = problems.parse_line("x_x1, 16, 64, 56, 56, 64, 1, 1, 1, 1, 0, 0, u8s8u8, relu")
        self.assertFalse(any("row_group" in c for c in candidates.space(flat, 32, SCHEMA)))

    def test_sample_takes_single_keys_first(self):
        p = problems.parse_line("y_x1, 16, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        n = len(candidates.singles(p, 32, SCHEMA))
        first = candidates.sample(p, 32, SCHEMA, n, seed=1)
        self.assertEqual(sorted(first),
                         sorted(candidates.format_config(c)
                                for c in candidates.singles(p, 32, SCHEMA)))

    def test_sample_is_deterministic_and_bounded(self):
        p = problems.parse_line("y_x1, 16, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        a = candidates.sample(p, 32, SCHEMA, 10, seed=3)
        self.assertEqual(a, candidates.sample(p, 32, SCHEMA, 10, seed=3))
        self.assertLessEqual(len(a), 10)
        for text in a:
            self.assertLessEqual(set(candidates.parse_config(text)), set(SCHEMA["config_keys"]))


class TestExport(unittest.TestCase):
    def test_document_checks_and_round_trips(self):
        p = problems.parse_line("r50_17_x5, 16, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        doc = export.document([(p, "mr=7:tiles_outer=1", 0.25, 0.2)], 32, SCHEMA)
        self.assertEqual(export.check(doc, SCHEMA), [])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.json")
            export.write(path, doc)
            with open(path) as f:
                back = json.load(f)
        self.assertEqual(back["entries"][0]["config"], "mr=7:tiles_outer=1")
        self.assertAlmostEqual(back["entries"][0]["gain"], 0.2)

    def test_check_flags_unknown_keys(self):
        doc = {"format": export.FORMAT, "version": export.VERSION,
               "entries": [{"match": {"bogus": 1}, "config": "mr=5:what=1"}]}
        self.assertEqual(len(export.check(doc, SCHEMA)), 2)

    def test_check_flags_values_the_planner_ignores(self):
        def errors(config, threads=32):
            doc = {"format": export.FORMAT, "version": export.VERSION,
                   "entries": [{"match": {"threads": threads}, "config": config}]}
            return export.check(doc, SCHEMA)
        self.assertEqual(len(errors("mr=999:kernel=bogus")), 2)
        for bad in ("mr=0", "mr=x", "mr", "mr=5 ", "staged=2", "tiles_outer=-1", "nr=48",
                    "mode=fast", "kernel=", "nr=64:mr=7", "oc_threads=3", "oc_blocks=0"):
            self.assertEqual(len(errors(bad)), 1, bad)
        for good in ("", "mr=12", "nr=64:mr=6", "oc_threads=4", "kernel=per_tap,mode=flat,staged=1",
                     "tiles_outer=1:row_group=3:row_chunks=2:chunk_pixels=96:oc_blocks=2"):
            self.assertEqual(errors(good), [], good)

    def test_check_flags_match_values_of_another_type(self):
        def errors(match):
            doc = {"format": export.FORMAT, "version": export.VERSION,
                   "entries": [{"match": match, "config": "mr=5"}]}
            return export.check(doc, SCHEMA)
        for bad in ({"oc": 64.0}, {"oc": "64"}, {"oc": True}, {"oc": None}, {"family": 1}):
            self.assertEqual(len(errors(bad)), 1, bad)
        self.assertEqual(errors({"family": "int8", "src": "u8", "oc": 64, "threads": 32}), [])

    def test_merge_keeps_every_file_problems_and_agreeing_hardware(self):
        def doc(problems, hardware):
            return {"format": export.FORMAT, "version": export.VERSION, "hardware": hardware,
                    "meta": {"problems": problems, "threads": 32},
                    "entries": [{"match": {"oc": 64}, "config": "mr=5"}]}
        hw = {"l2_kib": 1024}
        out = export.merge([doc(["a.txt", "b.txt"], hw), doc(["b.txt", "c.txt"], hw)])
        self.assertEqual(out["meta"]["problems"], ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(out["hardware"], hw)
        self.assertEqual(len(out["entries"]), 2)
        self.assertEqual(export.merge([doc([], hw), doc([], {"l2_kib": 2048})])["hardware"], {})

    def test_bundled_tunings_check(self):
        tunings = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "tunings")
        for name in sorted(os.listdir(tunings)):
            with open(os.path.join(tunings, name)) as f:
                self.assertEqual(export.check(json.load(f), SCHEMA), [], name)

    def test_result_table_parses(self):
        text = ("name  n  ic  avg_ms  min_ms  gflops\n"
                "a_x1  1  64  0.1000  0.0900  10.0\n")
        self.assertEqual(benchdnn.parse_table(text), {"a_x1": (0.1, 0.09)})


class TestCommands(unittest.TestCase):
    def test_plan_keeps_each_layer_of_every_batch_file(self):
        from native_conv_tuning import tune
        asked = []

        def plan_lines(bench, probs, threads, env=None):
            asked.extend(p.name for p in probs)
            return {p.name: "[CONV.NATIVE] plan" for p in probs}

        with tempfile.TemporaryDirectory() as d:
            argv = ["tune.py", "plan", "--bench", "benchdnn"]
            for n in (1, 16, 64):
                path = os.path.join(d, f"mb{n}.txt")
                with open(path, "w") as f:
                    f.write(f"r50_02_x3, {n}, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu\n")
                argv += ["--problems", path]
            with unittest.mock.patch.object(tune.benchdnn, "plan_lines", plan_lines), \
                    unittest.mock.patch.object(sys, "argv", argv), \
                    unittest.mock.patch("builtins.print") as printed:
                tune.main()
        self.assertEqual(len(set(asked)), 3)
        self.assertEqual(printed.call_count, 3)


class TestSearch(unittest.TestCase):
    def test_problems_without_every_baseline_timing_are_not_tuned(self):
        from native_conv_tuning import search
        a = problems.parse_line("a_x1, 16, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        b = problems.parse_line("b_x1, 16, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        runs = []

        def run(bench, probs, threads, tuning_file=None, env=None):
            runs.append(tuning_file)
            # b misses the first baseline run; every candidate is faster.
            ms = 0.5 if tuning_file else 1.0
            return {p.name: (ms, ms) for p in probs
                    if not (p.name.startswith("b_") and len(runs) == 1)}

        with unittest.mock.patch.object(search.benchdnn, "run", run), \
                unittest.mock.patch.object(search.benchdnn, "write_tuning",
                                           lambda *a, **k: None):
            won = search.tune([a, b], "benchdnn", 32, SCHEMA, rounds=2, log=lambda *_: None)
        self.assertEqual([p.name.split("_")[0] for p, *_ in won], ["a"])


if __name__ == "__main__":
    unittest.main()
