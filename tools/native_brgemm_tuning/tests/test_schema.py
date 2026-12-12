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
"""Schema loading: the fixture, the SchemaDump markers, normalization, keys, registry, hardware."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import ACCEL, BF16_RULE_KEYS, BLOCKS_RULE_KEYS, DESIGN, NO_BLOCKS, OLDER, RULES_OFF, SCHEMA  # noqa: E402

from native_brgemm_tuning import plan as PL  # noqa: E402
from native_brgemm_tuning import schema as S  # noqa: E402
from native_brgemm_tuning.candidates import canonical, key_applies, parse_settings  # noqa: E402
from native_brgemm_tuning.plan import AUTO_KEYS, BUILTIN_PARAMS, RULE_SWITCHES, builtin_params  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402

DESIGN_KEYS = ["nr", "mr", "mb", "kc", "col_groups", "schedule", "traversal", "threads_cap",
               "min_tiles_per_thread", "row_unit", "tile_rows", "tall_rows", "block_rows", "min_tile_cols",
               "row_split", "min_pass_k", "bf16_l2_pct", "kc_split", "l3_pct", "domain_threads", "int8_mr",
               "int8_cw", "int8_l2_pct", "int8_kc", "direct_store", "bias_in_dequant",
               "copy_block", "bf16_copy_par_min", "int8_copy_par_min"]
# The keys of the rules, after the design's keys.
RULE_KEYS = ["makespan", "min_gain_pct", "idle_pct", "decode_m", "l1_pass", "l1_pct", "l1_pass_max_mb",
             "traffic_groups"] + list(BF16_RULE_KEYS) + list(BLOCKS_RULE_KEYS)
# The cost model's switch, margin and inputs, after the rules' keys.
COST_KEYS = ["cost_model", "cm_gain_pct", "cm_short_rows", "cm_fma_pipes", "cm_fma_lat", "cm_call_cycles",
             "cm_tall_pct", "cm_l2_bytes", "cm_l3_cycles", "cm_mem_cycles", "cm_prefetch_kib", "cm_overlap_pct",
             "cm_reuse_pct", "cm_stream_cycles", "cm_sync_tiles", "cm_group_slab_pct", "cm_group_l3_pct",
             "cm_group_skew_pct", "cm_group_rows_pct", "cm_drift_kib", "cm_pass_kib", "cm_pass_calls",
             "cm_block_kib", "cm_block_k", "cm_int8_l1_pct", "cm_int4_min_m"]
# The keys of an M = 1 call, after the cost model's.
M1_KEYS = ["gemv", "gemv_blocks", "gemv_one_thread_pct"]
# The keys that came before the families' key tables, in the planner's order: the design's, nb after mb,
# unit_tiles after traversal, int4_l1_pct after int8_kc, f16_wide_min_m after the BF16 rules, then the cost
# model's and those of an M = 1 call.  A key a table adds takes its index there (the schema's order).
OLDER_KEYS = (DESIGN_KEYS[:3] + ["nb"] + DESIGN_KEYS[3:7] + ["unit_tiles"] + DESIGN_KEYS[7:24] + ["int4_l1_pct"]
              + DESIGN_KEYS[24:] + RULE_KEYS[:15] + ["f16_wide_min_m"] + RULE_KEYS[15:] + COST_KEYS + M1_KEYS)
# The keys of the planner's schema, in its order.
SCHEMA_KEYS = [k.name for k in SCHEMA.keys]
DESIGN_FIXTURE = os.path.join(os.path.dirname(S.FIXTURE), "schema_design.json")


class TestFixture(unittest.TestCase):
    def test_fixture_layout(self):
        # refresh_fixtures.sh writes the fixture through tune.py schema --extract.
        with open(S.FIXTURE, encoding="utf-8") as f:
            text = f.read()
        self.assertEqual(S.schema_text(json.loads(text)), text)

    def test_places_and_assumed_domain_of_the_dump(self):
        # The dump's CPU set, the cores of its team's places, the set's cores and domain, whether the plan took the
        # set's cores as one domain, and the machine's cores and domain reach the machine model, which carries them
        # through its overrides.
        u = SCHEMA.uarch
        self.assertEqual((u.cpuset_cpus, u.place_cores, u.domain_assumed, u.machine_cores, u.machine_domain),
                         (0, (), False, 64, 8))
        doc = json.loads(json.dumps(SCHEMA.doc))
        doc["hw"].update(cpuset_cpus=16, cpuset_cores=8, cpuset_l3_cores=8, place_cores=[2, 4, 6, 8],
                         domain_assumed=False, l3_domain_threads=0)
        u = S.Schema(doc, "placed").uarch
        fields = ("cpuset_cpus", "cpuset_cores", "set_domain", "place_cores", "domain_assumed", "machine_domain")
        want = (16, 8, 8, (2, 4, 6, 8), False, 0)
        self.assertEqual(tuple(getattr(u, f) for f in fields), want)
        self.assertEqual(tuple(getattr(u.with_overrides("l2_bytes=2097152"), f) for f in fields), want)
        doc["hw"].update(domain_assumed=True)
        self.assertTrue(S.Schema(doc, "assumed").uarch.domain_assumed)

    def test_keys_in_design_order(self):
        # The blocks schedule's pins: nb, its unit in columns, follows mb; unit_tiles, its unit in
        # tiles, follows traversal.
        self.assertEqual([k for k in SCHEMA_KEYS if k in OLDER_KEYS], OLDER_KEYS)
        self.assertEqual([k.name for k in DESIGN.keys], DESIGN_KEYS)
        self.assertEqual(SCHEMA.key("schedule").values, ["auto", "slice", "row_groups", "blocks"])

    def test_defaults_match_the_heuristic_parameters(self):
        for s in (SCHEMA, DESIGN, OLDER, NO_BLOCKS):
            hp = builtin_params(s)
            for k in s.keys:
                if k.default is None:
                    self.assertIn(k.name, AUTO_KEYS)
                    self.assertEqual(hp[k.name], k.auto, k.name)
                else:
                    self.assertIsNone(k.auto, k.name)
                    self.assertEqual(hp[k.name], k.default, k.name)
            # A rule switch the schema lacks is off: its build has no such rule.
            self.assertEqual([hp[k] for k in RULE_SWITCHES if k not in s.key_map],
                             [0] * sum(k not in s.key_map for k in RULE_SWITCHES), s.source)
        # The mirror reads every key of the schema, in its order; each rule switch defaults to 1 (on).
        self.assertEqual(builtin_params(SCHEMA), BUILTIN_PARAMS)
        self.assertEqual(list(BUILTIN_PARAMS), [k.name for k in SCHEMA.keys])
        self.assertTrue(all(PL.mirrored(k.name) for k in SCHEMA.keys))
        self.assertEqual([(SCHEMA.key(k).default, SCHEMA.key(k).min, SCHEMA.key(k).max) for k in RULE_SWITCHES],
                         [(1, 0, 1)] * len(RULE_SWITCHES))
        # row_unit's auto value is the rules' unit of 12 rows, a legal setting: setting it pins nothing.
        self.assertEqual((SCHEMA.key("row_unit").default, SCHEMA.key("row_unit").auto), (None, 12))
        self.assertEqual([builtin_params(SCHEMA)[k] for k in ("nb", "unit_tiles") + BLOCKS_RULE_KEYS],
                         [0, 0, 1, 1024, -1])
        self.assertEqual((SCHEMA.key("nb").min, SCHEMA.key("nb").max, SCHEMA.key("nb").check(24) is None),
                         (16, 1 << 20, False))

    def test_bits_columns(self):
        changing = [k.name for k in SCHEMA.keys if not k.same_bits("s8")]
        self.assertEqual(changing, ["bias_in_dequant"])
        self.assertTrue(SCHEMA.key("kc").applies_to("bf16"))
        self.assertFalse(SCHEMA.key("kc").applies_to("s8"))
        self.assertFalse(SCHEMA.key("int8_cw").applies_to("bf16"))
        bf16_only = list(BF16_RULE_KEYS) + ["bf16_blocks_min_m"]
        both = [k for k in RULE_KEYS if k not in bf16_only + ["int8_blocks_min_m"]]
        for name in both + ["min_pass_k", "nb", "unit_tiles"]:
            self.assertTrue(SCHEMA.key(name).applies_to("s8") and SCHEMA.key(name).applies_to("bf16"), name)
        for name in bf16_only:
            self.assertTrue(SCHEMA.key(name).applies_to("bf16") and not SCHEMA.key(name).applies_to("s8"), name)
        self.assertTrue(SCHEMA.key("int8_blocks_min_m").applies_to("s8"))
        self.assertFalse(SCHEMA.key("int8_blocks_min_m").applies_to("bf16"))
        self.assertFalse(DESIGN.key("min_pass_k").applies_to("s8"))
        # The families a key applies to, which a key of a dump without them takes from its
        # applies (a family module's key names fewer: those its module plans); a problem's
        # families are those of its format's routes.
        self.assertEqual(SCHEMA.key("kc").families, ("bf16", "f32", "f16", "f16_ph"))
        self.assertEqual(SCHEMA.key("int4_l1_pct").families, ("int4",))
        self.assertEqual(DESIGN.key("kc").families, SCHEMA.key("kc").families)
        older = S.Schema(dict(SCHEMA.doc, keys=[{f: v for f, v in d.items() if f != "families"}
                                                for d in SCHEMA.doc["keys"]]))
        for o, k in zip(older.keys, SCHEMA.keys):
            self.assertLessEqual(set(k.families), set(o.families), k.name)
        self.assertEqual(SCHEMA.key("bf16_traversal").families, ("bf16",))
        self.assertEqual(older.key("bf16_traversal").families, ("bf16", "f32", "f16", "f16_ph"))
        self.assertTrue(SCHEMA.key("kc").applies_to("f16_ph") and SCHEMA.key("kc").applies_to("f16"))
        self.assertFalse(SCHEMA.key("kc").applies_to("int4") or SCHEMA.key("kc").applies_to("s4"))
        self.assertEqual((S.WEIGHT_DTYPES, S.INT8_DTYPES, S.FLOAT_DTYPES),
                         (("bf16", "s8", "f32", "s4", "f16", "q4_0", "q8_0", "q4_k"),
                          ("s8", "s4", "q4_0", "q8_0", "q4_k"), ("bf16", "f32", "f16")))
        # A GGML format runs its storage format's kernels, whose keys the kernel rule (applies_to) takes; of a
        # family's table, only the family that plans the weight and those it builds on read the keys
        # (key_applies): int4's keys move no Q4_0 or Q4_K plan, theirs no s4 plan, the INT8 tile's every one.
        self.assertTrue(SCHEMA.key("int8_cw").applies_to("q4_0") and SCHEMA.key("int4_l1_pct").applies_to("s4"))
        for k, dtypes in (("int8_cw", ("s8", "s4", "q4_0", "q8_0", "q4_k")), ("int4_l1_pct", ("s4",)),
                          ("cm_int4_min_m", ("s4",)), ("q4_0_l1_pct", ("q4_0",)), ("cm_q4_k_min_m", ("q4_k",)),
                          ("kc", ("bf16", "f32", "f16"))):
            for d in S.WEIGHT_DTYPES:
                self.assertEqual(key_applies(SCHEMA.key(k), d), d in dtypes, (k, d))
        self.assertEqual(canonical({"int4_l1_pct": 60, "q4_0_l1_pct": 60}, SCHEMA, "q4_0"), {"q4_0_l1_pct": 60})

    def test_older_schema(self):
        self.assertEqual(S.schema_diff(DESIGN, SCHEMA),
                         ["key %s only in %s" % (k, SCHEMA.source) for k in SCHEMA_KEYS if k not in DESIGN_KEYS]
                         + ["key nr: values [16, 32] vs [16, 32, 64, 128]",
                            "key schedule: values ['auto', 'slice', 'row_groups'] vs "
                            + "['auto', 'slice', 'row_groups', 'blocks']",
                            "key row_unit: default 12 vs None", "key row_unit: auto None vs 12",
                            "key min_pass_k: applies 'bf16' vs 'both'",
                            "kernel bf16 nr 64: None vs (4095, 12, 2)", "kernel bf16 nr 128: None vs (4095, 12, 2)"]
                         + ["kernel f16 nr %d: None vs (4095, 12, 1)" % nr for nr in (16, 32, 64, 128)]
                         + ["kernel f16_ph nr %d: None vs (4095, 12, 1)" % nr for nr in SCHEMA.nr_widths("f16_ph")]
                         + ["kernel f32 nr %d: None vs (4095, 12, 1)" % nr for nr in (16, 32, 64, 128)]
                         # Tiles of 64 and 128 columns have the rows of their 32-column slab.
                         + [line for nr in (16, 32, 64, 128) for line in (
                             "kernel int4 nr %d (per_channel): None vs (4095, 12, 8)" % nr,
                             "kernel int4 nr %d (per_group): None vs %s" % (
                                 nr, (4095, 12, 8) if nr == 16 else (63, 6, 8)))]
                         + ["kernel int8 nr 16 (per_channel): None vs (4095, 12, 4)",
                            "kernel int8 nr 16 (per_channel/per_group): (4095, 12, 4) vs None",
                            "kernel int8 nr 16 (per_group): None vs (4095, 12, 4)",
                            "kernel int8 nr 32 (per_channel): None vs (4095, 12, 4)",
                            "kernel int8 nr 32 (per_channel/per_group): (4095, 12, 4) vs None",
                            "kernel int8 nr 32 (per_group): None vs (63, 6, 4)"]
                         + [line for nr in (64, 128) for line in (
                             "kernel int8 nr %d (per_channel): None vs (4095, 12, 4)" % nr,
                             "kernel int8 nr %d (per_group): None vs (63, 6, 4)" % nr)])
        self.assertEqual(S.schema_diff(NO_BLOCKS, SCHEMA)[-1],
                         "key schedule: values ['auto', 'slice', 'row_groups'] vs "
                         + "['auto', 'slice', 'row_groups', 'blocks']")
        with self.assertRaises(ValueError):
            parse_settings("makespan=1", DESIGN)
        self.assertEqual(parse_settings("l1_pass=0,l1_pct=50", SCHEMA), {"l1_pass": 0, "l1_pct": 50})
        # A build without the rule keys plans without the rules, its calls quantizing their source before the tile
        # region.
        for p in (Problem("bf16", 32, 4096, 4096), Problem("s8", 32, 4096, 4096), Problem("bf16", 128, 1536, 4096)):
            off = PL.resolve(p, parse_settings(RULES_OFF + ",int8_dq_fuse=0", SCHEMA), DESIGN.uarch, SCHEMA).plan
            self.assertNotEqual(off, PL.builtin_plan(p, DESIGN.uarch, SCHEMA), p)
            self.assertEqual(PL.builtin_plan(p, DESIGN.uarch, DESIGN), off, p)

    def test_registry(self):
        self.assertTrue(SCHEMA.covers("bf16", 6, 16))
        self.assertFalse(SCHEMA.covers("bf16", 7, 16))
        self.assertTrue(SCHEMA.covers("bf16", 12, 32))
        self.assertTrue(SCHEMA.covers("bf16", 12, 128))  # tiles of 32-column slabs
        self.assertIsNone(SCHEMA.caps("bf16", 256))
        # Every type's tiles of 64 and 128 columns, with the rows and schemes of the slab.
        self.assertTrue(SCHEMA.covers("int8", 12, 64))
        self.assertTrue(SCHEMA.covers("int8", 6, 128, "per_group"))
        self.assertFalse(SCHEMA.covers("int8", 7, 128, "per_group"))
        self.assertIsNone(SCHEMA.caps("int8", 256))
        s8, s8_group = SCHEMA.route_of("s8"), SCHEMA.route_of("s8", "per_group")
        self.assertEqual((SCHEMA.route_max_mr(s8, 3), SCHEMA.route_max_mr(s8, 4)), (0, 12))
        self.assertEqual((SCHEMA.route_max_mr(s8, 2), SCHEMA.route_max_mr(s8_group, 2)), (12, 6))
        # A float plan carries the rows of the per-channel INT8 kernels.
        self.assertEqual(SCHEMA.route_max_mr(SCHEMA.route_of("bf16"), 2), 12)
        for kind in ("bf16", "int8", "int4", "f32", "f16", "f16_ph"):
            self.assertEqual(SCHEMA.nr_widths(kind), [16, 32, 64, 128], kind)
        self.assertEqual(S.kernel_kind("f32"), "f32")
        # s4 weights run the INT4 group kernels (rows 1 .. 12 at 16 columns, 1 .. 6 at 32), a weight of one
        # group over K the kernels of one group (1 .. 12 at both); f16 weights the F16_PH kernels where the
        # registry has them (also two blocks wide), else the F16 kernels.
        s4, s4_one = SCHEMA.route_of("s4", "per_group"), SCHEMA.route_of("s4", "per_group", one_group=True)
        self.assertEqual((S.kernel_kind("s4"), SCHEMA.route_max_mr(s4, 1), SCHEMA.route_max_mr(s4, 2)), ("int4", 12, 6))
        self.assertEqual((SCHEMA.route_max_mr(s4_one, 1), SCHEMA.route_max_mr(s4_one, 2)), (12, 12))
        self.assertEqual(SCHEMA.caps("int4", 128, "per_channel").max_mr, 12)
        self.assertEqual(SCHEMA.caps("int4", 32, "per_group").schemes, ("per_group",))
        self.assertEqual(SCHEMA.caps("int4", 32, "per_channel").schemes, ("per_channel",))
        self.assertTrue(SCHEMA.covers("int4", 12, 32, "per_channel"))
        self.assertFalse(SCHEMA.covers("int4", 7, 32, "per_group"))
        self.assertEqual((s4_one.schemes, s4.schemes), (("per_channel",), ("per_group",)))
        self.assertEqual((s4_one.cls, s4.cls, SCHEMA.route_of("s8").cls), ("group", "group", "channel"))
        # A build without the kernels of one group runs every s4 weight on the group kernels.
        group_only = S.Schema(dict(SCHEMA.doc, kernels=[
            k for k in SCHEMA.doc["kernels"] if not (k["kind"] == "int4" and k["int8_schemes"] == ["per_channel"])]))
        self.assertEqual((group_only.route_of("s4", "per_group", one_group=True).schemes,
                          group_only.caps("int4", 32, "per_channel")), (("per_group",), None))
        # Without a scheme, caps and covers take what the library's caps(kind, nr) takes: the INT4
        # group kernels and the per-channel INT8 kernels, with or without the kernels of one group.
        for s in (SCHEMA, group_only):
            self.assertEqual(s.caps("int4", 32), s.caps("int4", 32, "per_group"))
            self.assertEqual(s.caps("int4", 32).schemes, ("per_group",))
            self.assertEqual((s.covers("int4", 6, 32), s.covers("int4", 7, 32)), (True, False))
            self.assertEqual(s.caps("int8", 32), s.caps("int8", 32, "per_channel"))
        # A family that lists no scheme serves every scheme, for the routes as for caps.
        unlisted = S.Schema(dict(SCHEMA.doc, kernels=[
            dict(k, int8_schemes=[]) if k["kind"] == "int4" else k for k in group_only.doc["kernels"]]))
        self.assertEqual(unlisted.route_of("s4", "per_group", one_group=True).schemes, ("per_channel",))
        self.assertEqual(unlisted.caps("int4", 32, "per_channel"), unlisted.caps("int4", 32))
        self.assertEqual(SCHEMA.nr_widths("f16"), [16, 32, 64, 128])
        kinds = {c.kind for c in SCHEMA.kernels}
        self.assertEqual(SCHEMA.kind_of("f16"), "f16_ph" if "f16_ph" in kinds else "f16")
        if "f16_ph" in kinds:
            self.assertEqual(SCHEMA.nr_widths("f16_ph"), [16, 32, 64, 128])
        self.assertEqual(set(kinds) - set(S.KERNEL_KINDS), set())
        # The INT8 kernels of a scheme at a width take 1 .. max_mr rows.
        self.assertTrue(SCHEMA.covers("int8", 12, 32, "per_channel"))
        self.assertTrue(SCHEMA.covers("int8", 6, 32, "per_group"))
        self.assertFalse(SCHEMA.covers("int8", 0, 16, "per_channel"))
        self.assertTrue(SCHEMA.covers("int8", 12, 64, "per_channel"))
        self.assertFalse(SCHEMA.covers("int8", 1, 48, "per_channel"))

    def test_hardware_and_uarch(self):
        # The fixture's example machine: L3 domains of 8 cores and 32 MiB, AVX512-FP16.
        self.assertEqual((SCHEMA.hw.l1d_kib, SCHEMA.hw.l2_kib, SCHEMA.hw.l3_kib), (48, 1024, 32768))
        self.assertEqual(SCHEMA.hw.isa, ["avx512f", "avx512bf16", "avx512vnni", "avx512fp16"])
        self.assertTrue(SCHEMA.uarch.complete)
        # Its compute model, the class default of a CPU the library's table does not hold, and
        # each family's path.
        self.assertEqual(SCHEMA.uarch.dot_source, "default")
        self.assertEqual(SCHEMA.uarch.dot["bf16"], S.Dot(2.0, 6))
        self.assertEqual(SCHEMA.uarch.dot["int8"].chains, 12)
        self.assertEqual({n: f.path for n, f in SCHEMA.families.items()},
                         {"bf16": "bf16", "int8": "int8", "f32": "fp32", "int4": "int4", "f16": "f16_widen",
                          "f16_ph": "fp16"})
        self.assertEqual((SCHEMA.uarch.l3_bytes, SCHEMA.uarch.family_l3_cores, SCHEMA.uarch.l3_domain_cores),
                         (32 << 20, 8, 8))
        self.assertEqual((SCHEMA.hw.vendor, SCHEMA.hw.family, SCHEMA.hw.model, SCHEMA.hw.stepping),
                         ("ExampleVendor", 1, 1, 0))
        self.assertTrue(SCHEMA.doc["uarch"]["avx512fp16"])

    def test_accel_engine(self):
        # The example machine has no accel engine, nor does a dump that predates the field; an engine
        # is present only with a version and the permission of the OS.
        self.assertEqual(SCHEMA.hw.accel, S.AccelCaps())
        self.assertFalse(SCHEMA.hw.accel.present)
        self.assertFalse(SCHEMA.doc["uarch"]["accel"]["priced"])
        hw = {k: v for k, v in SCHEMA.doc["hw"].items() if k != "accel"}
        self.assertEqual(S.Hardware(hw).accel, S.AccelCaps())
        caps = S.Hardware(dict(hw, accel={"version": 1, "ops": ["int8", "bf16"], "os_ready": True,
                                          "op_k": {"int8": 4, "bf16": 2, "f16": 0}})).accel
        self.assertEqual((caps.present, caps.ops), (True, ("int8", "bf16")))
        self.assertEqual(caps.op_k, (("int8", 4), ("bf16", 2)))
        # The accel terms are items of the machine model, as the library takes them (apply_native_uarch), named
        # after the dump's ops; they leave the vector model as it is.
        self.assertEqual(tuple(SCHEMA.doc["uarch"]["accel"]["rate"]), S.ACCEL_OPS)
        base = S.Uarch()
        u = base.with_overrides("accel_int8_rate=3,accel_fp8_rate=1.5,accel_lat=5,accel_drain=7,accel_panel=11,"
                                "accel_session=13,accel_smt_pct=40")
        self.assertEqual(u.accel, {"accel_int8_rate": 3.0, "accel_fp8_rate": 1.5, "accel_lat": 5, "accel_drain": 7,
                                   "accel_panel": 11, "accel_session": 13, "accel_smt_pct": 40})
        self.assertEqual((u.dot, u.dot_source, u.fma_ports), (base.dot, base.dot_source, base.fma_ports))
        for bad in ("accel_lat=0", "accel_lat=65", "accel_lat=2.5", "accel_smt_pct=101", "accel_drain=1048577",
                    "accel_int8_rate=0", "accel_int8_rate=65", "accel_vec_rate=1", "accel_cfg=1"):
            with self.assertRaises(S.SchemaError, msg=bad):
                base.with_overrides(bad)
        self.assertFalse(S.Hardware(dict(hw, accel={"version": 1})).accel.present)

    def test_the_accel_terms_of_a_dump_round_trip(self):
        # The dump's uarch.accel (a rate per op, then the other terms, zero where no item set one) loads as the
        # terms the items set and writes back in the dump's form.
        dump = json.loads(json.dumps(SCHEMA.doc["uarch"]))
        self.assertEqual(S.Uarch.from_dict(dump).accel, {})
        self.assertEqual(S.Uarch.from_dict(dump).to_dict()["accel"], dump["accel"])
        dump["accel"] = dict(dump["accel"], rate=dict(dump["accel"]["rate"], int8=4.0, int4=0.5), latency=3, drain=9)
        u = S.Uarch.from_dict(dump)
        self.assertEqual(u.accel, {"accel_int8_rate": 4.0, "accel_int4_rate": 0.5, "accel_lat": 3, "accel_drain": 9})
        self.assertFalse(u.accel_priced)
        self.assertEqual(u.to_dict()["accel"], dump["accel"])
        items = S.Uarch().with_overrides("accel_bf16_rate=2.5,accel_lat=5,accel_drain=7,accel_panel=11,"
                                         "accel_session=13,accel_smt_pct=40")
        self.assertTrue(items.accel_priced)
        back = S.Uarch.from_dict(items.to_dict())
        self.assertEqual(back.accel, items.accel)
        self.assertEqual(back.to_dict(), items.to_dict())
        self.assertEqual(items.to_dict()["accel"],
                         {"rate": dict({o: 0.0 for o in S.ACCEL_OPS}, bf16=2.5), "latency": 5, "drain": 7,
                          "panel": 11, "session": 13, "smt_pct": 40, "priced": True})

    def test_engines_of_families_routes_and_kernels(self):
        # Today's families, and so their kernels, are the vector engine's; the per-channel route
        # leaves int32 rows. A dump that predates the fields reads the same.
        for f in SCHEMA.families.values():
            self.assertEqual((f.engine, f.acc, f.a_layout, f.accel_ops), ("vec", "regs", "rows", ()))
        rows = {(fmt.name, r.cls): r.rows for fmt in SCHEMA.formats.values() for r in fmt.routes}
        self.assertEqual(rows[("s8", "channel")], "i32")
        self.assertEqual({v for k, v in rows.items() if k[1] != "channel"}, {"f32"})
        for k in SCHEMA.kernels:
            self.assertEqual((k.engine, k.tile_mt, k.tile_nt), ("vec", 0, 0))
        family = dict(SCHEMA.doc["families"][0])
        for name in ("engine", "acc", "a_layout", "accel_ops"):
            family.pop(name)
        self.assertEqual(S.Family(family).engine, "vec")
        route = dict(SCHEMA.doc["formats"][1]["routes"][0])
        route.pop("rows")
        self.assertEqual(S.Route(route).rows, "i32")

    def test_base_routes(self):
        # Every route of today computes itself (native_route_base), as does every route of a dump that predates
        # the field; a route of another engine computes its format's vec route, and a problem's route is a vec
        # route, though the registry has kernels of the other engine's family (helpers.ACCEL, synthetic).
        for fmt in SCHEMA.formats.values():
            self.assertEqual([r.base for r in fmt.routes], list(range(len(fmt.routes))), fmt.name)
            self.assertEqual(fmt.vec_routes(), fmt.routes, fmt.name)
        old = dict(SCHEMA.doc["formats"][4])
        old["routes"] = [{k: v for k, v in r.items() if k != "base"} for r in old["routes"]]
        self.assertEqual([r.base for r in S.Format(old).routes], [0, 1])
        bf16 = ACCEL.formats["bf16"]
        self.assertEqual([r.family for r in bf16.routes], ["bf16", "accel_bf16"])
        self.assertIs(bf16.base_of(bf16.routes[1]), bf16.routes[0])
        self.assertEqual([r.family for r in bf16.vec_routes()], ["bf16"])
        self.assertTrue(any(c.kind == "accel_bf16" for c in ACCEL.kernels))
        self.assertEqual(ACCEL.route_of("bf16").family, "bf16")
        self.assertEqual(ACCEL.families["accel_bf16"].engine, "accel")
        self.assertTrue(ACCEL.hw.accel.present)

    def test_machine_model(self):
        from op_perf_utility.tests.helpers import example_doc
        # A dump of a build without the model: its fma_ports on every path, the class default's
        # latencies; with it, its paths (the class default for a path it lacks), here the synthetic
        # machine's INT8 path with the chain count its rate and latency give.
        old = S.Uarch.from_dict({"l1d_bytes": 49152, "fma_ports": 1})
        self.assertEqual((old.dot_source, old.dot["int8"], old.dot["bf16"]),
                         ("fma_ports", S.Dot(1.0, 6), S.Dot(1.0, 6)))
        ex = example_doc()["compute"]["int8"]
        int8 = S.Dot(float(ex["instr_per_cycle"]), int(round(ex["latency_cycles"])))
        new = S.Uarch.from_dict({"fma_ports": 2, "dot": {"int8": {"ipc": int8.ipc, "latency": int8.latency,
                                                                  "chains": int8.chains}},
                                 "dot_source": "default"})
        self.assertEqual((new.dot["int8"], new.dot["int8"].chains, new.dot["bf16"]),
                         (int8, int8.chains, S.Dot(2.0, 6)))
        # --uarch takes the paths as ZENDNNL_MATMUL_NATIVE_UARCH does; fma_ports sets every path.
        u = new.with_overrides("int8_ipc=4, int8_lat=5,\tbf16_ipc=1")
        self.assertEqual((u.dot["int8"], u.dot["bf16"].ipc, u.fma_ports, u.dot_source), (S.Dot(4.0, 5), 1.0, 1, "env"))
        self.assertEqual(new.dot["int8"], int8)
        self.assertTrue(all(d.ipc == 1.0 for d in new.with_overrides("fma_ports=1").dot.values()))
        # What the library refuses: a number that is not finite or out of its range, an empty item,
        # a space inside an item.
        for bad in ("int8_ipc=0", "int9_ipc=2", "int8_lat=2.5", "int8_lat=65", "int8_ipc=x", "dot=1",
                    "bf16_lat=inf", "int8_lat=1e10", "int8_lat=nan", "fp32_ipc=1e400", "mem_cycles=inf",
                    "mem_cycles=1e400", "stream_cycles=-1e300", "int8_ipc=0x4", "int8_ipc=4,", "int8_ipc=4,,bf16_ipc=1",
                    "int8_ipc =4", "int8_ipc= 4", "family_l3_cores= 8"):
            with self.assertRaises(S.SchemaError, msg=bad):
                new.with_overrides(bad)
        self.assertEqual(S.Uarch.from_dict(new.to_dict()).dot, new.dot)
        # A chain count of the probe's sweep is the path's chains over ceil(ipc x latency), and
        # a dump that gives another count than that product gives one.
        c = new.with_overrides("int8_chains=20")
        self.assertEqual((c.dot["int8"].chains, c.dot["int8"].ipc, c.dot["int8"].latency),
                         (20, int8.ipc, int8.latency))
        self.assertEqual(c.dot["bf16"].chains, 12)
        self.assertEqual(S.Uarch.from_dict(c.to_dict()).dot, c.dot)
        self.assertEqual(c.with_overrides("int8_ipc=1").dot["int8"].chains, 20)
        for bad in ("int8_chains=0", "int8_chains=65", "int8_chains=2.5", "int8_chains=x"):
            with self.assertRaises(S.SchemaError, msg=bad):
                new.with_overrides(bad)
        # The path of a problem's kernels and its model.
        self.assertEqual(SCHEMA.path_of(Problem("s4", 8, 4096, 4096, group=128, scale_bytes=2)), "int4")
        self.assertEqual(SCHEMA.path_of(Problem("bf16", 8, 4096, 4096)), "bf16")
        self.assertEqual(SCHEMA.dot_of(Problem("bf16", 8, 4096, 4096)), S.Dot(2.0, 6))

    def test_with_machine(self):
        with open(S.FIXTURE) as f:
            fixture = json.load(f)
        dump = json.loads(json.dumps(fixture))
        dump["hw"].update(vendor="OtherVendor", model=9, l3_kib=65536)
        dump["hw_match"].update(vendor="OtherVendor", model=9, l3_kib=65536)
        dump["uarch"]["l3_bytes"] = 64 << 20
        kept = S.with_machine(dump, fixture)
        self.assertEqual(kept, fixture)
        self.assertEqual(S.schema_text(kept), S.schema_text(fixture))
        # The dump's fields and order; a field the example machine lacks needs a value first.
        dump["uarch"]["new_field"] = 1
        with self.assertRaises(S.SchemaError):
            S.with_machine(dump, fixture)

    def test_hardware_fields(self):
        with open(S.FIXTURE) as f:
            self.assertEqual(SCHEMA.hw_match, json.load(f)["hw_match"])
        # The design fixture has no hw_match: the fields come from its hardware and uarch blocks.
        self.assertEqual(DESIGN.hw_match, {
            "vendor": "AuthenticAMD", "family": 26, "model": 2, "stepping": 1,
            "isa": ["avx512f", "avx512bf16", "avx512vnni"], "l1d_kib": 48, "l2_kib": 1024, "l3_kib": 32768,
            "l3_cores": 8, "smt": 2, "l3_threads": 16, "cores": 128, "logical_cpus": 256})
        self.assertEqual(list(DESIGN.hw_match), list(S.HW_KEYS))
        with open(DESIGN_FIXTURE) as f:
            doc = json.load(f)
        # A dump's hw_match is taken as it is.
        dumped = {"vendor": "ExampleVendor", "family": 1, "model": 2, "isa": ["avx512f"], "l3_cores": 16}
        self.assertEqual(S.Schema(dict(doc, hw_match=dumped)).hw_match, dumped)
        # A dump without the identity: a zero count left out, the plan's domain from the topology.
        hw = {k: v for k, v in doc["hw"].items() if k not in ("vendor", "family", "model", "stepping")}
        old = S.Schema(dict(doc, hw=dict(hw, smt=0, l3_domain_threads=32), uarch={"family_l3_cores": 8}))
        self.assertNotIn("vendor", old.hw_match)
        self.assertNotIn("family", old.hw_match)
        self.assertNotIn("smt", old.hw_match)
        self.assertEqual(old.hw_match["l3_cores"], 32)
        self.assertEqual(old.hw_match["l3_threads"], 32)
        # An unknown identity is left out; a zero stepping is kept.
        unknown = S.Schema(dict(doc, hw=dict(doc["hw"], family=-1, model=-1, stepping=0)))
        self.assertNotIn("family", unknown.hw_match)
        self.assertEqual(unknown.hw_match["stepping"], 0)
        self.assertIn("hardware fields:", SCHEMA.summary())


class TestKeys(unittest.TestCase):
    def test_parse_format(self):
        self.assertTrue(SCHEMA.key("row_split").parse("On"))
        self.assertFalse(SCHEMA.key("row_split").parse("false"))
        self.assertEqual(SCHEMA.key("row_split").format(False), "0")
        self.assertEqual(SCHEMA.key("int8_cw").parse("16/32"), [32, 16])
        self.assertEqual(SCHEMA.key("int8_cw").format([16, 32]), "32/16")
        self.assertEqual(SCHEMA.key("schedule").parse(" Row_Groups "), "row_groups")
        for key, text in (("nr", "16x"), ("row_split", "2"), ("int8_cw", "a/16")):
            with self.assertRaises(ValueError):
                SCHEMA.key(key).parse(text)

    def test_static_ranges(self):
        bad = {"nr": 256, "mr": 13, "min_pass_k": 255, "int8_kc": 6, "int8_cw": [32, 64], "min_tile_cols": 64,
               "schedule": "rows", "row_split": 1}
        for key, v in bad.items():
            self.assertIsNotNone(SCHEMA.key(key).check(v), key)
        good = {"nr": 128, "mr": 12, "min_pass_k": 256, "int8_kc": 8, "int8_cw": [16], "min_tile_cols": 32,
                "schedule": "slice", "row_split": False, "bf16_copy_par_min": 1 << 40}
        for key, v in good.items():
            self.assertIsNone(SCHEMA.key(key).check(v), key)

    def test_json_types(self):
        self.assertEqual(SCHEMA.key("int8_cw").to_json([16, 32, 16]), [32, 16])
        self.assertIs(SCHEMA.key("direct_store").to_json(0), False)
        with self.assertRaises(ValueError):
            SCHEMA.key("nr").from_json(True)
        with self.assertRaises(ValueError):
            SCHEMA.key("direct_store").from_json(1)


class TestLoading(unittest.TestCase):
    def _write(self, text):
        f = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
        f.write(text)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_gtest_log_with_markers(self):
        with open(S.FIXTURE) as f:
            body = f.read()
        log = "[ RUN      ] NativeConfigSchema.SchemaDump\n%s\n%s\n%s\n[       OK ]\n" % (
            S.BEGIN_MARK, body, S.END_MARK)
        s = S.load_schema(self._write(log))
        self.assertEqual(len(s.keys), len(SCHEMA.keys))
        with self.assertRaises(S.SchemaError):
            S.load_schema(self._write("%s\n{}\n" % S.BEGIN_MARK))

    def test_normalized_spellings(self):
        doc = {
            "keys": {"nr": {"type": "int", "values": [16, 32], "default": "auto", "dtype": "both"},
                     "bias_in_dequant": {"type": "bool", "default": "1", "dtype": "s8", "bits_same": False}},
            "registry": [{"kind": "s8", "nr": 32, "mr_mask": [1, 2, 3, 4, 5, 6]}],
            "hardware": {"l1d_kib": 48, "l2_kib": 1024, "l3_kib": 32768, "smt": 2, "l3_domain_threads": 16},
        }
        s = S.Schema(doc)
        self.assertEqual(s.key("bias_in_dequant").applies, "int8")
        self.assertFalse(s.key("bias_in_dequant").same_bits("s8"))
        self.assertIs(s.key("bias_in_dequant").default, True)
        self.assertEqual(s.caps("int8", 32).max_mr, 6)
        self.assertIsNone(s.uarch.family_l3_cores)  # not in the hardware block
        self.assertEqual(s.uarch.plan_domain, 8)  # l3_domain_threads 16 / smt 2
        self.assertTrue(s.uarch.complete)
        self.assertEqual(s.uarch.with_overrides("family_l3_cores=8").family_l3_cores, 8)
        with self.assertRaises(S.SchemaError):
            s.uarch.with_overrides("cores=8")

    def test_int8_kernels_per_scheme(self):
        # The fixture's per-channel and per-group families, at 16 and 32 columns and tiles of 64 and 128.
        self.assertEqual(SCHEMA.nr_widths("int8"), [16, 32, 64, 128])
        self.assertEqual(SCHEMA.caps("int8", 32).schemes, ("per_channel",))
        self.assertEqual(SCHEMA.caps("int8", 32, "per_group").schemes, ("per_group",))
        self.assertTrue(SCHEMA.covers("int8", 12, 32))
        self.assertFalse(SCHEMA.covers("int8", 7, 32, "per_group"))
        self.assertTrue(SCHEMA.covers("bf16", 12, 32, "per_group"))  # BF16 kernels serve no INT8 scheme
        self.assertIn("schemes=per_group", SCHEMA.summary())
        with open(S.FIXTURE) as f:
            doc = json.load(f)
        no_group32 = [k for k in doc["kernels"]
                      if not (k["nr"] == 32 and k["kind"] == "int8" and k["int8_schemes"] == ["per_group"])]
        s = S.Schema(dict(doc, kernels=no_group32))
        self.assertEqual(S.schema_diff(SCHEMA, s), ["kernel int8 nr 32 (per_group): (63, 6, 4) vs None"])
        self.assertEqual(s.route_max_mr(s.route_of("s8", "per_group"), 2), 0)
        # A family that names no scheme serves every scheme.
        older = S.Schema(dict(doc, kernels=[dict(k, int8_schemes=[]) for k in doc["kernels"]
                                            if "per_group" not in k["int8_schemes"]]))
        self.assertEqual(older.route_max_mr(older.route_of("s8", "per_group"), 2), 12)

    def test_l3_domain_of_the_plan(self):
        hw = dict(SCHEMA.doc["hw"], l3_domain_threads=64, smt=2)
        u = S.Uarch.from_hw(S.Hardware(hw))
        self.assertEqual((u.l3_domain_cores, u.plan_domain), (32, 32))
        self.assertEqual(u.physical_cores, S.Hardware(hw).physical_cores)
        self.assertTrue(u.complete)
        self.assertEqual(S.Uarch.from_dict({"physical_cores": 32}).physical_cores, 32)
        self.assertEqual(S.Uarch.from_dict({}).physical_cores, 0)  # an older dump: one L2 a thread
        no_topology = S.Uarch.from_hw(S.Hardware(dict(hw, l3_domain_threads=0)))
        self.assertEqual(no_topology.l3_domain_cores, 0)
        self.assertIsNone(no_topology.plan_domain)  # neither field: the heuristic cannot run
        self.assertFalse(no_topology.complete)
        self.assertEqual(no_topology.with_overrides("family_l3_cores=8").plan_domain, 8)
        self.assertEqual(S.Uarch.from_dict({"family_l3_cores": 8, "l3_domain_cores": 32}).plan_domain, 32)

    def test_a_schema_without_the_ggml_formats_refuses_their_problems(self):
        # A dump of a library without the GGML formats (no ggml block) holds none of their weight types: a problem
        # of one is refused where the problems are loaded, naming the schema, instead of failing when it is routed.
        with open(S.FIXTURE) as f:
            doc = json.load(f)
        del doc["ggml"]
        path = self._write(json.dumps(doc))
        older = S.load_schema(path)
        q4_0 = Problem("q4_0", 8, 4096, 4096, int8_scheme="per_group", group=32)
        s8 = Problem("s8", 8, 4096, 4096)
        older.check_problems([s8])
        SCHEMA.check_problems([s8, q4_0])
        with self.assertRaises(S.SchemaError) as e:
            older.check_problems([s8, q4_0])
        self.assertIn(path, str(e.exception))
        self.assertIn("no weight type q4_0", str(e.exception))
        self.assertIn("GGML formats", str(e.exception))
        # A campaign over that schema refuses its GGML problems when it loads them.
        from native_brgemm_tuning import tune as T
        work = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(work, ignore_errors=True))
        with open(os.path.join(work, T.CAMPAIGN), "w") as f:
            json.dump({"schema": path, "uarch": "family_l3_cores=8", "problems": [s8.to_dict(), q4_0.to_dict()],
                       "m_classes": "1,2-4:4", "backend": {"backend": "synthetic", "threads": 4}}, f)
        with self.assertRaises(SystemExit) as e:
            T.Campaign(work)
        self.assertIn(path, str(e.exception.code))
        self.assertIn("q4_0", str(e.exception.code))

    def test_a_dump_without_the_formats_holds_no_ggml_format(self):
        # A dump of a build before the formats (no formats or ggml block) takes its other formats from the fixture,
        # but none of the fixture's GGML formats, which its library cannot load: it offers none of their weight
        # types, and their problems are refused where they are loaded, naming the schema, while the fixture's dump
        # keeps every format.
        with open(S.FIXTURE) as f:
            doc = json.load(f)
        del doc["formats"], doc["ggml"]
        path = self._write(json.dumps(doc))
        legacy = S.load_schema(path)
        plain = [f["name"] for f in S.fixture_tables()["formats"]]
        ggml = list(S.GGML_FAMILIES)

        def description(s, name):
            f = s.formats[name]
            return dict(vars(f), routes=[vars(r) for r in f.routes])

        self.assertEqual(list(legacy.formats), plain)
        self.assertEqual([description(legacy, d) for d in plain], [description(SCHEMA, d) for d in plain])
        self.assertEqual(list(DESIGN.formats), plain)
        self.assertEqual(list(SCHEMA.formats), plain + ggml)
        probs = [Problem(d, 8, 4096, 4096) for d in ggml]
        SCHEMA.check_problems(probs)
        legacy.check_problems([Problem("s8", 8, 4096, 4096), Problem("s4", 8, 4096, 4096, group=128)])
        for p in probs:
            with self.assertRaises(S.SchemaError) as e:
                legacy.check_problems([p])
            self.assertIn("%s holds no weight type %s (GGML formats" % (path, p.dtype), str(e.exception))
        # tune.py refuses them on that schema, and init takes its other weight types with --dtypes.
        from native_brgemm_tuning import tune as T
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        shapes, work = os.path.join(tmp.name, "shapes.tsv"), os.path.join(tmp.name, "camp")
        with open(shapes, "w") as f:
            f.write("model\tname\tN\tK\twei\tcalls\tm_lo\tm_hi\n"
                    "m\tup\t4096\t4096\tbf16\t1\t8\t8\nm\tdown\t4096\t4096\tq4_k\t1\t8\t8\n")
        init = ["init", "--workdir", work, "--schema", path, "--threads", "32", "--backend", "synthetic",
                "--m-classes", "2-8:8"]
        for argv in (init + ["--shapes", shapes], init + ["--problem", "dtype=q8_0,m=8,n=4096,k=4096"],
                     ["space", "--schema", path, "--problem", "dtype=q4_0,m=8,n=4096,k=4096,threads=32"]):
            with self.assertRaises(SystemExit) as e:
                T.main(argv)
            self.assertIn("%s holds no weight type" % path, str(e.exception.code), argv)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(T.main(init + ["--shapes", shapes, "--dtypes", "bf16"]), 0)
        self.assertEqual([p.dtype for p in T.Campaign(work).problems], ["bf16"])

    def test_diff(self):
        with open(S.FIXTURE) as f:
            doc = json.load(f)
        doc["keys"][0]["values"] = [16]
        diff = S.schema_diff(SCHEMA, S.Schema(doc, "changed"))
        self.assertTrue(any("nr" in d and "values" in d for d in diff), diff)


if __name__ == "__main__":
    unittest.main()
