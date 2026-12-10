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

from native_conv_tuning import candidates, export, families, gate, problems, schema  # noqa: E402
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

    def test_pads_per_side_dilation_and_groups(self):
        p = problems.parse_line("s_x1, 1, 64, 56, 56, 64, 3, 3, 2, 2, 0:1, 1:0, u8s8u8, relu, "
                                "native, dil=2:1")
        self.assertEqual((p.pt, p.pb, p.pl, p.pr, p.dh, p.dw), (0, 1, 1, 0, 2, 1))
        self.assertEqual((p.oh, p.ow), (27, 28))
        m = p.match(32)
        self.assertEqual((m["pt"], m["pb"], m["pl"], m["pr"], m["dh"], m["dw"]),
                         (0, 1, 1, 0, 2, 1))
        self.assertEqual((m["oh"], m["ow"]), (27, 28))
        self.assertTrue(p.padded)
        self.assertEqual(problems.parse_line(p.line()).key(), p.key())
        g = problems.parse_line("g_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, groups=8, bf16, none")
        self.assertEqual((g.groups, g.dt, g.post), (8, "bf16", "none"))
        d = problems.parse_line("d_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, bf16, relu, "
                                "depthwise=1")
        self.assertTrue(d.depthwise)
        self.assertNotEqual(d.key(), g.key())
        self.assertEqual(problems.parse_line(g.line()).key(), g.key())
        self.assertEqual(problems.parse_line(d.line()).key(), d.key())
        flat = problems.parse_line("f_x1, 1, 64, 56, 56, 64, 1, 1, 1, 1, 0, 0:0, u8s8u8, relu")
        self.assertFalse(flat.padded)
        self.assertEqual(flat.line().split(", ")[10:12], ["0", "0"])

    def test_weight_cache_fields_are_kept_and_leave_the_workload(self):
        base = "w_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu"
        p = problems.parse_line(base + ", inplace=1, wcache=1")
        self.assertEqual((p.wcache, p.inplace), (1, True))
        again = problems.parse_line(p.line())
        self.assertEqual((again.wcache, again.inplace), (1, True))
        self.assertIn("wcache=1", p.line())
        self.assertIn("inplace=1", p.line())
        plain = problems.parse_line(base)
        self.assertEqual((plain.wcache, plain.inplace), (None, False))
        self.assertNotIn("wcache", plain.line())
        self.assertNotIn("inplace", plain.line())
        self.assertEqual(p.key(), plain.key())
        self.assertEqual(p.match(32), plain.match(32))

    def test_unknown_fields_and_bad_pads_are_refused(self):
        for line in ("x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, stride=2",
                     "x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, depthwise=2",
                     "x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, wcache=3",
                     "x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, inplace=2",
                     "x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1x2, 1, u8s8u8, relu"):
            with self.assertRaises(ValueError, msg=line):
                problems.parse_line(line)

    def test_lines_benchdnn_skips_are_refused(self):
        for tail in ("3, 3, 1, 1, 1:, 1", "3, 3, 1, 1, -1, 1", "3, 3, 1, 1, 1, 1, dil=0",
                     "3, 3, 1, 1, 1, 1, groups=0", "3, 3, 1, 1, 1, 1, groups=5",
                     "3, 3, 0, 1, 1, 1", "3, 3, 1, 1, 1, 1, groups=2, depthwise=1"):
            line = f"x_x1, 1, 64, 56, 56, 64, {tail}, u8s8u8, relu"
            with self.assertRaises(ValueError, msg=line):
                problems.parse_line(line)
        # A filter past the padded input by less than the stride: C++ division would give an
        # output row; the line is no convolution.
        with self.assertRaises(ValueError):
            problems.parse_line("x_x1, 1, 64, 4, 4, 64, 5, 5, 2, 2, 0, 0, u8s8u8, relu")
        p = problems.parse_line("x_x1, 1, 64, 4, 4, 64, 5, 5, 2, 2, 1:0, 1:0, u8s8u8, relu")
        self.assertEqual((p.oh, p.ow), (1, 1))

    def test_types_outside_the_native_families_are_refused(self):
        with self.assertRaises(problems.OtherType):
            problems.parse_line("x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, f32, relu")
        with self.assertRaises(ValueError):
            problems.parse_line("x_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u9, relu")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.txt")
            with open(path, "w") as f:
                f.write("f_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, f32, relu\n"
                        "b_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, bf16, relu\n")
            with unittest.mock.patch("sys.stderr"):
                self.assertEqual([p.name for p in problems.load(path)], ["b_x1"])

    def test_lines_are_read_and_refused_as_benchdnn_does(self):
        base = "a_x1, 1, 8, 8, 8, 8, 1, 1, 1, 1, 0, 0"
        for line in ("a x1, 1, 8, 8, 8, 8, 1, 1, 1, 1, 0, 0", ", 1, 8, 8, 8, 8, 1, 1, 1, 1, 0, 0",
                     "a_x1, 1, 8, 4294967296, 8, 8, 1, 1, 1, 1, 0, 0",
                     "a_x1, 1, 1, 2147483647, 2147483647, 1, 1, 1, 1, 1, 0, 0",
                     "a_x1, 1, 8, 8, 8, 8, 3, 3, 1, 1, 1, 1, dil=2, dil=1",
                     "a_x1, ², 8, 8, 8, 8, 1, 1, 1, 1, 0, 0",
                     base + ", u8s8u8, relu, nativ", base + ", u8s8u8, relu, native, hwoi",
                     base + ", u8s8u8, relu, native, oihw, x",
                     base + ", u8s8u8, relu, native, oihw, 1, 0",
                     base + ", u8s8u8, relu, native, oihw, 1, 2, -1",
                     base + ", u8s8u8, relu, native, oihw, 1, 2, 0, 9"):
            with self.assertRaises(ValueError, msg=line):
                problems.parse_line(line)
        p = problems.parse_line("a_x1, 1, 8, 8, 8, 8, 3, 3, 1, 1, 1: 2, 0, u8s8u8, relu, native, "
                                "oihw, 4, , , dil=2: 1")
        self.assertEqual((p.pt, p.pb, p.dh, p.dw, p.threads), (1, 2, 2, 1, 4))
        self.assertEqual(problems.other_threads([p], 4), [])
        self.assertEqual(problems.other_threads([p], 16), ["a_x1"])
        self.assertIsNone(problems.parse_line(base).threads)

    def test_line_keeps_a_layout_other_than_the_default(self):
        g = problems.parse_line("g_x1, 1, 64, 28, 28, 64, 3, 3, 1, 1, 1, 1, bf16, relu, "
                                "reference, oihw, groups=4")
        self.assertIn(", oihw", g.line())
        self.assertNotIn("hwio", problems.parse_line(
            "g_x1, 1, 64, 28, 28, 64, 3, 3, 1, 1, 1, 1, bf16, relu, groups=4").line())
        d = problems.parse_line("d_x1, 1, 64, 28, 28, 64, 3, 3, 1, 1, 1, 1, bf16, relu, native, "
                                "hwio")
        self.assertIn(", hwio", d.line())
        self.assertEqual(problems.parse_line(d.line()).layout, "hwio")

    def test_load_checks_the_threads_of_every_line_before_dropping_repeats(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.txt")
            with open(path, "w") as f:
                f.write("a_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, native, oihw, "
                        "16\n"
                        "a_x1, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, native, oihw, "
                        "8\n")
            self.assertEqual(len(problems.load(path)), 1)
            with self.assertRaises(ValueError):
                problems.load(path, 16)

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
        # Up to the channel blocks: 32 and 64 at 64 threads on 2048 channels.
        wide = problems.parse_line("w_x1, 1, 512, 7, 7, 2048, 1, 1, 1, 1, 0, 0, u8s8u8, relu")
        tg = {c["oc_threads"] for c in candidates.space(wide, 64, SCHEMA)}
        self.assertLessEqual({32, 64}, tg)

    def test_timing_runs_pin_their_threads(self):
        seen = {}

        def fake_run(cmd, cwd, env, **kw):
            seen.clear()
            seen.update(env)
            return unittest.mock.Mock(returncode=0, stdout="", stderr="")
        caller = {"ZENDNNL_CONV_NATIVE_UARCH": "fork_us=9", "ZENDNNL_MATMUL_NATIVE_UARCH": "a=1",
                  "ZENDNNL_CONV_NATIVE_CONFIG": "mr=5", "ZENDNNL_CONV_NATIVE_TUNING_FILE": "t",
                  "OMP_SCHEDULE": "static"}
        with unittest.mock.patch.object(benchdnn.subprocess, "run", fake_run), \
                unittest.mock.patch.dict(os.environ, caller):
            for k in ("OMP_PROC_BIND", "OMP_PLACES"):
                os.environ.pop(k, None)
            benchdnn.run_file("benchdnn", __file__, 8)
            self.assertEqual((seen["OMP_PROC_BIND"], seen["OMP_PLACES"]), ("close", "cores"))
            # The planner's inputs are the run's own: the caller's are not passed on.
            for k in benchdnn.NOT_INHERITED:
                self.assertNotIn(k, seen)
            self.assertEqual(seen["OMP_SCHEDULE"], "static")
            benchdnn.run_file("benchdnn", __file__, 8, env={"OMP_PROC_BIND": "spread",
                                                            "ZENDNNL_CONV_NATIVE_UARCH": "x=1",
                                                            "OMP_SCHEDULE": None})
            self.assertEqual(seen["OMP_PROC_BIND"], "spread")
            self.assertEqual(seen["ZENDNNL_CONV_NATIVE_UARCH"], "x=1")
            self.assertNotIn("OMP_SCHEDULE", seen)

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
        doc = export.document([(p, "mr=7:tiles_outer=1", 0.25, 0.2)], 32, SCHEMA, hardware={})
        self.assertEqual(export.check(doc, SCHEMA), [])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.json")
            export.write(path, doc)
            with open(path) as f:
                back = json.load(f)
        self.assertEqual(back["entries"][0]["config"], "mr=7:tiles_outer=1")
        # Nothing measured: no time and no gain.
        self.assertEqual(set(back["entries"][0]), {"id", "match", "config"})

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
                    "mode=fast", "kernel=", "nr=64:mr=7", "oc_threads=3", "oc_blocks=0", "",
                    "oc_blocks=99999999999999999999"):
            self.assertEqual(len(errors(bad)), 1, bad)
        # Numbers as the planner's strtoll reads them.
        for good in ("mr=12", "nr=64:mr=6", "oc_threads=4", "kernel=per_tap,mode=flat,staged=1",
                     "tiles_outer=1:row_group=3:row_chunks=2:chunk_pixels=96:oc_blocks=2",
                     "mr= 5", "nr=+64", "nr=064"):
            self.assertEqual(errors(good), [], good)

    def test_check_reads_the_file_as_the_loader_does(self):
        def doc(**kw):
            return dict({"format": export.FORMAT, "version": export.VERSION,
                         "entries": [{"match": {"oc": 64}, "config": "mr=5"}]}, **kw)
        self.assertEqual(export.check(doc(), SCHEMA), [])
        # Files the loader ignores.
        for bad in (doc(version=2.0), doc(version=True), {"format": export.FORMAT, "version": 2},
                    doc(entries={"a": 1}), [doc()]):
            self.assertNotEqual(export.check(bad, SCHEMA), [], bad)
        # Entries it skips, or that never apply; one of no match applies to every call.
        for e in (1, {"match": {"oc": 64}}, {"match": {"oc": 64}, "config": 5},
                  {"match": "a_x1", "config": "mr=5"}, {"match": ["int8"], "config": "mr=5"},
                  {"match": {"family": "INT8"}, "config": "mr=5"},
                  {"match": {"dst": "f16"}, "config": "mr=5"},
                  {"match": {"oc": 1 << 63}, "config": "mr=5"}):
            self.assertEqual(len(export.check(doc(entries=[e]), SCHEMA)), 1, e)
        self.assertEqual(export.check(doc(entries=[{"config": "mr=5"}]), SCHEMA), [])

        # An oc_threads against each thread count a list names.
        def of_threads(config):
            return export.check(doc(entries=[{"match": {"threads": [16, 32]},
                                              "config": config}]), SCHEMA)
        self.assertEqual(len(of_threads("oc_threads=3")), 2)
        self.assertEqual(len(of_threads("oc_threads=32")), 1)
        self.assertEqual(of_threads("oc_threads=4"), [])

    def test_check_flags_match_values_of_another_type(self):
        def errors(match):
            doc = {"format": export.FORMAT, "version": export.VERSION,
                   "entries": [{"match": match, "config": "mr=5"}]}
            return export.check(doc, SCHEMA)
        for bad in ({"oc": 64.0}, {"oc": "64"}, {"oc": True}, {"oc": None}, {"family": 1},
                    {"n": []}, {"n": [1.5]}, {"n": {"lo": 1}}, {"n": {"min": 9, "max": 8}}):
            self.assertEqual(len(errors(bad)), 1, bad)
        self.assertEqual(errors({"family": "int8", "src": "u8", "oc": 64, "threads": 32}), [])
        self.assertEqual(errors({"n": [1, 16], "ih": {"min": 7, "max": 14}, "oc": {"min": 64}}),
                         [])

    def test_check_flags_entries_past_the_loader_limit(self):
        doc = {"format": export.FORMAT, "version": export.VERSION,
               "entries": [{"config": "mr=5"}] * (export.MAX_ENTRIES + 1)}
        self.assertEqual(len(export.check(doc, SCHEMA)), 1)
        doc["entries"] = doc["entries"][:export.MAX_ENTRIES]
        self.assertEqual(export.check(doc, SCHEMA), [])

    def test_read_file_applies_the_loader_limits(self):
        def doc(meta):
            return json.dumps({"format": export.FORMAT, "version": 1, "meta": meta,
                               "entries": [{"config": "mr=5"}]})

        def nested(levels):
            return json.loads("[" * levels + "]" * levels)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.json")
            # The root object is a level: 127 arrays in meta read, 128 do not.
            for levels, ok in ((127, True), (128, False)):
                with open(path, "w") as f:
                    f.write(doc(nested(levels)))
                if ok:
                    self.assertEqual(export.read_file(path)["version"], 1)
                else:
                    with self.assertRaises(ValueError):
                        export.read_file(path)
            with open(path, "w") as f:
                f.write(doc({}))
                f.truncate(export.MAX_FILE_BYTES + 1)
            with self.assertRaises(ValueError):
                export.read_file(path)
            if hasattr(os, "mkfifo"):
                fifo = os.path.join(d, "fifo")
                os.mkfifo(fifo)
                with self.assertRaises(ValueError):
                    export.read_file(fifo)

    def test_entries_carry_their_problem_as_id(self):
        p = problems.parse_line("r50_17_x5, 16, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        doc = export.document([(p, "mr=7", 0.25, 0.2)], 32, SCHEMA, hardware={})
        self.assertEqual(doc["entries"][0]["id"], "r50_17_x5")
        self.assertEqual(export.check(doc, SCHEMA), [])
        doc["entries"][0]["id"] = 5
        self.assertEqual(len(export.check(doc, SCHEMA)), 1)

    def test_match_names_are_the_schema_tables(self):
        self.assertIn("families", SCHEMA)
        names = export.match_names(SCHEMA)
        self.assertEqual({k: set(v) for k, v in names.items()},
                         {k: set(v) for k, v in export.MATCH_NAMES.items()})
        old = {k: v for k, v in SCHEMA.items() if k not in ("families", "routes")}
        self.assertIs(export.match_names(old), export.MATCH_NAMES)
        # Each benchdnn type names a family, one of its inputs and an output of its route.
        families = {f["name"]: f for f in SCHEMA["families"]}
        routes = {r["family"]: r for r in SCHEMA["routes"]}
        for dt, (family, src, dst) in problems.DTYPES.items():
            self.assertIn(src, families[family]["src"], dt)
            self.assertIn(dst, routes[family]["dst"], dt)

    def test_a_key_of_other_families_is_dropped_for_a_call(self):
        def errors(match, schema):
            doc = {"format": export.FORMAT, "version": export.VERSION,
                   "entries": [{"match": match, "config": "mr=5:tiles_outer=1"}]}
            return export.check(doc, schema)
        keys = dict(SCHEMA["config_keys"], mr=dict(SCHEMA["config_keys"]["mr"], families=["bf16"]))
        narrowed = dict(SCHEMA, config_keys=keys)
        self.assertTrue(all("families" not in k for k in SCHEMA["config_keys"].values()))
        self.assertEqual(errors({"family": "int8"}, SCHEMA), [])
        self.assertEqual(len(errors({"family": "int8"}, narrowed)), 1)
        self.assertEqual(errors({"family": "bf16"}, narrowed), [])
        self.assertEqual(errors({"oc": 64}, narrowed), [])
        # An input or an output of INT8 calls alone names the family too.
        self.assertEqual(len(errors({"src": "u8"}, narrowed)), 1)
        self.assertEqual(len(errors({"dst": "s8"}, narrowed)), 1)
        self.assertEqual(errors({"src": "bf16"}, narrowed), [])
        self.assertEqual(errors({"dst": "f32"}, narrowed), [])
        # Names of calls of different families match no call.
        self.assertEqual(len(errors({"family": "int8", "src": "bf16"}, SCHEMA)), 1)
        self.assertEqual(errors({"family": "int8", "src": "s8", "dst": "bf16"}, SCHEMA), [])

    def test_candidate_tiles_are_tiles_of_the_kernels(self):
        caps = {(k["family"], k["nr"]): k["max_mr"] for k in SCHEMA["kernels"]
                if k["kind"] == "brgemm"}
        for family, module in families.MODULES.items():
            for nr, mr in module.TILES:
                self.assertLessEqual(mr, caps.get((family, nr), 0), (family, nr, mr))

    def test_every_family_of_the_planner_has_a_module(self):
        self.assertEqual(set(families.MODULES), {f["name"] for f in SCHEMA["families"]})
        srcs = {f["name"]: f["src"] for f in SCHEMA["families"]}
        dsts = {r["family"]: r["dst"] for r in SCHEMA["routes"]}
        for family, module in families.MODULES.items():
            self.assertEqual(module.FAMILY, family)
            for dt, (src, dst) in module.DTYPES.items():
                self.assertIs(families.of_dtype(dt), module)
                self.assertIn(src, srcs[family], dt)
                self.assertIn(dst, dsts[family], dt)

    def test_a_family_module_changes_no_candidates_of_another(self):
        int8 = problems.parse_line("a_x1, 1, 64, 14, 14, 128, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        bf16 = problems.parse_line("b_x1, 1, 64, 14, 14, 128, 3, 3, 1, 1, 1, 1, bf16, relu")
        before = (candidates.space(int8, 32, SCHEMA), candidates.space(bf16, 32, SCHEMA))
        with unittest.mock.patch.object(families.int8, "TILES", ((32, 4),)):
            after = (candidates.space(int8, 32, SCHEMA), candidates.space(bf16, 32, SCHEMA))
        self.assertNotEqual(after[0], before[0])
        self.assertEqual(after[1], before[1])

    def test_a_family_of_the_schema_reaches_the_checks(self):
        def errors(match, schema):
            doc = {"format": export.FORMAT, "version": export.VERSION,
                   "entries": [{"match": match, "config": "mr=5"}]}
            return export.check(doc, schema)
        grown = dict(SCHEMA, families=SCHEMA["families"] + [
            dict(SCHEMA["families"][0], name="next", src=["s16"])], routes=SCHEMA["routes"] + [
            {"name": "next", "family": "next", "dst": ["s32"], "rows": "i32"}])
        match = {"family": "next", "src": "s16", "dst": "s32"}
        self.assertEqual(len(errors(match, SCHEMA)), 3)
        self.assertEqual(errors(match, grown), [])

    def test_the_schema_lists_the_constant_keys_and_the_machine_terms(self):
        for key in ("units_per_thread", "stage_max_ow", "tiles_outer_kib", "grid_gain_pct",
                    "chunk_src_kib"):
            self.assertIn("default", SCHEMA["config_keys"][key], key)
        self.assertIn("int8_ipc", SCHEMA["uarch_keys"])
        self.assertEqual(export.config_errors("grid_gain_pct=101", SCHEMA), [
            "grid_gain_pct=101: grid_gain_pct is out of range"])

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
        # A version 2 block left out would apply everywhere: the merge refuses other blocks.
        with self.assertRaises(ValueError):
            export.merge([doc([], hw), doc([], {"l2_kib": 2048})])
        old = [dict(doc([], h), version=export.UNCHECKED_VERSION) for h in (hw, {"l2_kib": 2048})]
        self.assertEqual(export.merge(old)["hardware"], {})
        with self.assertRaises(ValueError):
            export.merge([doc([], hw), old[0]])

    def test_document_takes_the_hardware_block_of_the_schema_machine(self):
        p = problems.parse_line("r50_17_x5, 16, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        schema = dict(SCHEMA, hw_match={"vendor": "AuthenticAMD", "family": 26, "model": 2,
                                        "isa": ["avx512f", "avx512bf16", "avx512vnni"],
                                        "l1d_kib": 48, "l2_kib": 1024, "l3_kib": 32768,
                                        "l3_cores": 8, "smt": 2, "cores": 128})
        doc = export.document([(p, "mr=7", 0.25, 0.2)], 32, schema)
        self.assertEqual(doc["version"], 2)
        self.assertEqual(set(doc["hardware"]), set(export.HW_DEFAULT_KEYS))
        self.assertEqual(export.check(doc, schema), [])
        self.assertEqual(export.hardware_block(schema, ["isa", "l3_cores", "logical_cpus"]),
                         {"isa": ["avx512f", "avx512bf16", "avx512vnni"], "l3_cores": 8})
        with self.assertRaises(ValueError):
            export.hardware_block(schema, ["l4_kib"])
        with self.assertRaises(ValueError):
            export.hardware_block({k: v for k, v in schema.items() if k != "hw_match"})

    def test_check_flags_measured_numbers_and_the_fixture_is_an_example_machine(self):
        for measured in ({"gain": 0.1}, {"heuristic_ms": 0.2, "tuned_ms": 0.18}):
            doc = {"format": export.FORMAT, "version": export.VERSION, "hardware": {},
                   "entries": [dict({"match": {"oc": 64}, "config": "mr=5"}, **measured)]}
            self.assertEqual(len(export.check(doc, SCHEMA)), 1, measured)
        self.assertEqual(SCHEMA["hw_match"]["vendor"], "ExampleVendor")
        dump = dict(SCHEMA, hw_match={"vendor": "AuthenticAMD", "family": 26},
                    hardware={"l2_kib": 2048}, tuning_version=99)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "dump.json")
            with open(path, "w") as f:
                json.dump(dump, f)
            refreshed = schema.with_machine_of(schema.load(path), schema.FIXTURE)
        self.assertEqual(refreshed["hw_match"], SCHEMA["hw_match"])
        self.assertEqual(refreshed["hardware"], SCHEMA["hardware"])
        self.assertEqual(refreshed["tuning_version"], 99)

    def test_a_refresh_takes_the_terms_a_dump_adds_and_keeps_the_example_values(self):
        accel = dict(SCHEMA["uarch"]["accel"], next_term=3)
        dump = dict(SCHEMA, uarch=dict(SCHEMA["uarch"], ghz=4.9, accel=accel))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "dump.json")
            with open(path, "w") as f:
                json.dump(dump, f)
            taken = []
            refreshed = schema.with_machine_of(schema.load(path), schema.FIXTURE, taken)
        self.assertEqual(refreshed["uarch"]["ghz"], SCHEMA["uarch"]["ghz"])
        self.assertEqual(refreshed["uarch"]["accel"]["next_term"], 3)
        self.assertEqual(list(refreshed["uarch"]["accel"]), list(accel))
        self.assertEqual(taken, ["uarch.accel.next_term"])

    def test_the_example_machine_holds_every_term_of_the_model(self):
        uarch, keys = SCHEMA["uarch"], SCHEMA["uarch_accel_keys"]
        self.assertEqual(set(uarch), set(SCHEMA["uarch_keys"]) | {"accel"})
        self.assertEqual(set(uarch["accel"]["rate"]), set(keys["ops"]))
        fields = {"lat": "latency"}
        terms = {fields.get(t[len("accel_"):], t[len("accel_"):]) for t in keys["terms"]}
        self.assertEqual(set(uarch["accel"]) - {"rate", "priced"}, terms)

    def test_check_flags_hardware_blocks_the_loader_ignores(self):
        def errors(hw, version=export.VERSION):
            doc = {"format": export.FORMAT, "version": version, "hardware": hw, "entries": []}
            return export.check(doc, SCHEMA)
        for bad in ({"l4_kib": 1}, {"vendor": 1}, {"vendor": []}, {"isa": ["avx512_foo"]},
                    {"isa": 1}, {"l2_kib": "1024"}, {"l2_kib": []}, {"l2_kib": 1.5},
                    {"l2_kib": {"min": 2048, "max": 1024}}, {"l2_kib": {"lo": 1}}, [1]):
            self.assertEqual(len(errors(bad)), 1, bad)
        for good in ({}, {"vendor": "AuthenticAMD"}, {"vendor": ["AuthenticAMD", "GenuineIntel"]},
                     {"isa": []}, {"isa": "avx512vnni"}, {"l2_kib": [1024, 2048]},
                     {"l2_kib": {"min": 1024}}, {"l3_cores": {"min": 8, "max": 16}}):
            self.assertEqual(errors(good), [], good)
        # A version 1 block is not checked.
        self.assertEqual(errors({"avx512vnni": True}, export.UNCHECKED_VERSION), [])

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

    def test_result_table_of_pads_per_side_parses(self):
        text = ("name  ph   pw   dil  groups     algo    avg_ms  min_ms  gflops\n"
                "a_x1  0:1  1:0  2    1          native  0.1000  0.0900  10.0\n"
                "b_x1  1    1    1    depthwise  onednn  0.2000  0.1900  5.0\n")
        self.assertEqual(benchdnn.parse_table(text), {"a_x1": (0.1, 0.09), "b_x1": (0.2, 0.19)})

    def test_rows_native_declined_are_not_timings(self):
        text = ("name  algo  avg_ms  min_ms  gflops\n"
                "a_x1  native  0.1000  0.0900  10.0\n"
                "b_x1  native(declined)  0.0500  0.0400  20.0\n")
        self.assertEqual(benchdnn.parse_table(text), {"a_x1": (0.1, 0.09)})

    def test_declined_plan_lines_are_not_plans(self):
        text = ("a_x1: [CONV.NATIVE] kernel=brgemm mode=rows source=heuristic\n"
                "b_x1: [CONV.NATIVE] declined: an INT8 reduction past the exact int32 range\n"
                "conv: a log line\n")
        plans, declined = benchdnn.parse_plans(text)
        self.assertEqual(list(plans), ["a_x1"])
        self.assertEqual(declined, {"b_x1": "an INT8 reduction past the exact int32 range"})


class TestCommands(unittest.TestCase):
    def test_plan_keeps_each_layer_of_every_batch_file(self):
        from native_conv_tuning import tune
        asked = []

        def plan_lines(bench, probs, threads, env=None):
            asked.extend(p.name for p in probs)
            return {p.name: "[CONV.NATIVE] plan" for p in probs}, {}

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

    def test_ab_of_a_file_the_planner_takes_nothing_of_times_nothing(self):
        from native_conv_tuning import ab, search
        p = problems.parse_line("a_x1, 16, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu")
        name = search._unique([p])[0].name
        ignored = ("[COMMON ][warning]:ZENDNNL_CONV_NATIVE_TUNING_FILE: t.json ignored: it does "
                   f"not apply to this CPU\n{name}: [CONV.NATIVE] int8 mr=12 source=heuristic\n")
        logged = []
        with unittest.mock.patch.object(ab.benchdnn, "plan_text", return_value=ignored), \
                unittest.mock.patch.object(ab.benchdnn, "run", side_effect=AssertionError):
            self.assertIsNone(ab.ab([p], "benchdnn", 16, "t.json", log=logged.append))
        self.assertTrue(any("does not apply" in line for line in logged))
        tuned = f"{name}: [CONV.NATIVE] int8 mr=5 source=tuned\n"
        with unittest.mock.patch.object(ab.benchdnn, "plan_text", return_value=tuned), \
                unittest.mock.patch.object(ab.benchdnn, "run",
                                           return_value={name: (1.0, 1.0)}):
            self.assertEqual(ab.ab([p], "benchdnn", 16, "t.json", 1, log=lambda *_: None),
                             (1.0, 1.0))

    def test_run_refuses_the_example_machine_and_problems_of_other_threads(self):
        from native_conv_tuning import tune
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.txt")
            with open(path, "w") as f:
                f.write("a_x1, 16, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, native, oihw, "
                        "4\n")
            run = ["tune.py", "run", "--bench", "b", "--problems", path, "--out",
                   os.path.join(d, "t.json"), "--threads", "4"]
            with unittest.mock.patch.object(sys, "argv", run + ["--schema", schema.FIXTURE]), \
                    unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as e:
                    tune.main()
            self.assertEqual(e.exception.code, 2)
            plan = ["tune.py", "plan", "--bench", "b", "--problems", path, "--threads", "16"]
            with unittest.mock.patch.object(sys, "argv", plan):
                with self.assertRaises(SystemExit) as e:
                    tune.main()
            self.assertIn("threads other than 16", str(e.exception.code))

    def test_plans_exits_3_on_a_failed_run_and_refuses_bad_thread_counts(self):
        from native_conv_tuning import tune
        argv = ["tune.py", "plans", "--bench-a", "a", "--bench-b", "b"]
        with unittest.mock.patch.object(tune.gate, "plans", side_effect=RuntimeError("exited")), \
                unittest.mock.patch.object(sys, "argv", argv), \
                unittest.mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit) as e:
                tune.main()
        self.assertEqual(e.exception.code, 3)
        for counts in (",", "x", "0"):
            with unittest.mock.patch.object(sys, "argv", argv + ["--thread-counts", counts]), \
                    unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as e:
                    tune.main()
            self.assertEqual(e.exception.code, 2, counts)


class TestSearch(unittest.TestCase):
    def test_a_grouped_problem_does_not_stand_for_the_dense_one_of_its_shape(self):
        from native_conv_tuning import search
        g = problems.parse_line("g_x1, 1, 64, 28, 28, 64, 3, 3, 1, 1, 1, 1, bf16, relu, groups=4")
        d = problems.parse_line("d_x1, 1, 64, 28, 28, 64, 3, 3, 1, 1, 1, 1, bf16, relu")
        self.assertEqual(g.match(16), d.match(16))
        self.assertEqual([p.name for p in search._one_per_match([g, d], 16)], ["g_x1", "d_x1"])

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


class TestGate(unittest.TestCase):
    PLAN = "[CONV.NATIVE] int8 kernel=brgemm mode=rows nr=32 mr=12 source=heuristic"

    def run_with(self, a_text, b_text, configs=("",), rows=()):
        """gate.plans of builds printing a_text and b_text over an input of rows [(name,
        threads)]."""
        def run_file(bench, path, threads, tuning_file=None, env=None, config=None):
            self.assertEqual(env["CONV_BENCH_PLAN_ONLY"], "1")
            self.assertIsNone(tuning_file)
            text = a_text if bench == "a" else b_text
            return text(config) if callable(text) else text
        with unittest.mock.patch.object(gate.benchdnn, "run_file", run_file), \
                unittest.mock.patch.object(gate, "input_rows", lambda path: list(rows)):
            return gate.plans("a", "b", ["p.txt"], [16], configs, log=lambda *_: None)

    def test_each_config_is_compared(self):
        same = f"x_x1: {self.PLAN}\n"
        moved = f"x_x1: {self.PLAN.replace('mode=rows', 'mode=flat')}\n"
        b = lambda config: moved if config == "mode=flat" else same  # noqa: E731
        self.assertEqual(self.run_with(same, b, ("",)), 0)
        self.assertEqual(self.run_with(same, b, ("", "mode=flat")), 1)
        self.assertIn("kernel=per_tap", gate.CONFIGS)
        self.assertIn("mode=flat", gate.CONFIGS)
        self.assertIn("", gate.CONFIGS)

    def test_the_same_plans_pass(self):
        text = f"x_x1: {self.PLAN}\ny_x1: [CONV.NATIVE] declined: a grouped convolution\n"
        self.assertEqual(self.run_with(text, text), 0)

    def test_a_moved_declined_or_missing_plan_fails(self):
        a = f"x_x1: {self.PLAN}\n"
        for b in (f"x_x1: {self.PLAN.replace('mr=12', 'mr=6')}\n",
                  "x_x1: [CONV.NATIVE] declined: a grouped convolution\n", "x_x1: \n"):
            self.assertEqual(self.run_with(a, b), 1, b)

    def test_a_plan_line_a_warning_split_is_its_names(self):
        split = (f"r_x1: [COMMON ][warning][0.0004]:conv native: ignoring oc_threads=2, which "
                 f"does not divide the 5 threads\n{self.PLAN}\nname  n  ic\n")
        self.assertEqual(gate._plans(split), {("r_x1", 1): self.PLAN})
        self.assertEqual(self.run_with(split, f"r_x1: {self.PLAN}\n"), 0)

    def test_lines_of_one_name_are_compared_each(self):
        moved = self.PLAN.replace("mr=12", "mr=6")
        a = f"r_x1: {moved}\nr_x1: {self.PLAN}\n"
        b = f"r_x1: {self.PLAN}\nr_x1: {self.PLAN}\n"
        self.assertEqual(self.run_with(a, b), 1)
        self.assertEqual(gate._plans(b), {("r_x1", 1): self.PLAN, ("r_x1", 2): self.PLAN})

    def test_inputs_without_a_native_plan_compare_nothing(self):
        self.assertEqual(self.run_with("x_x1: \n", "x_x1: \n"), gate.NOTHING_COMPARED)
        declined = "x_x1: [CONV.NATIVE] declined: no AVX512-BF16\n"
        self.assertEqual(self.run_with(declined, declined), gate.NOTHING_COMPARED)
        self.assertNotEqual(gate.NOTHING_COMPARED, 2)  # argparse's usage errors

    def test_a_plan_line_two_warnings_split_is_its_names(self):
        split = ("r_x1: [COMMON ][warning]:conv native: one\n[COMMON ][warning]:conv native: two\n"
                 f"{self.PLAN}\nr_x1: {self.PLAN.replace('mr=12', 'mr=6')}\n")
        self.assertEqual(gate._plans(split),
                         {("r_x1", 1): self.PLAN, ("r_x1", 2): self.PLAN.replace("mr=12", "mr=6")})

    def test_a_name_holding_a_hash_keeps_its_own_line(self):
        moved = self.PLAN.replace("mr=12", "mr=6")
        a = f"x: {self.PLAN}\nx: {self.PLAN}\nx#2: {self.PLAN}\n"
        b = f"x: {self.PLAN}\nx: {moved}\nx#2: {self.PLAN}\n"
        self.assertEqual(self.run_with(a, b), 1)

    def test_a_line_of_the_inputs_neither_build_reports_fails(self):
        text = f"x_x1: {self.PLAN}\n"
        self.assertEqual(self.run_with(text, text, rows=[("x_x1", "")]), 0)
        self.assertEqual(self.run_with(text, text, rows=[("x_x1", ""), ("y_x1", "")]), 1)

    def test_lines_of_their_own_threads_are_refused_before_any_run(self):
        with self.assertRaises(ValueError):
            self.run_with(lambda c: self.fail("ran"), "", rows=[("x_x1", "4")])
        self.assertEqual(self.run_with(f"x_x1: {self.PLAN}\n", f"x_x1: {self.PLAN}\n",
                                       rows=[("x_x1", "0")]), 0)

    def test_input_rows_keep_every_line_and_its_threads(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.txt")
            with open(path, "w") as f:
                f.write("# a comment\n\nx_x1, 1, 8, 8, 8, 8, 3, 3, 1, 1, 1, 1, u8s8u8, relu\n"
                        "x_x1, 1, 8, 8, 8, 8, 3, 3, 1, 1, 1, 1, f32, relu, native, oihw, 4\n"
                        "g_x1, 1, 8, 8, 8, 8, 3, 3, 1, 1, 1, 1, bf16, relu, , , , , , groups=2\n")
            self.assertEqual(gate.input_rows(path), [("x_x1", ""), ("x_x1", "4"), ("g_x1", "")])

    def test_objects_compares_the_conv_and_pooling_objects(self):
        done = unittest.mock.Mock(returncode=1)
        with unittest.mock.patch.object(gate.subprocess, "run", return_value=done) as run:
            self.assertEqual(gate.objects("A", "B", "conv_native_planner.cpp.o"), 1)
        cmd = run.call_args[0][0]
        self.assertEqual(cmd[1:5], [gate.AB, "objects", "A", "B"])
        self.assertEqual(cmd[cmd.index("--parts") + 1], "conv,pooling")
        self.assertEqual(cmd[cmd.index("--list") + 1], "conv_native_planner.cpp.o")
        self.assertTrue(os.path.isfile(gate.AB))

    def test_the_corpus_parses_and_names_each_line_once(self):
        for path in gate.CORPUS:
            self.assertTrue(os.path.isfile(path), path)
        names = []
        with open(gate.CORPUS[-1]) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    names.append(line.split(",")[0])
                    if ", f32," not in line:
                        problems.parse_line(line)
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
