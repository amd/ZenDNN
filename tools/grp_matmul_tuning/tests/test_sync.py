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
"""The tuner against the library: its settings table, filters, plan line and tuning-file constants, read from
the sources of this checkout, and from a schema dump (NTileFlatParallelSchema.SchemaDump's JSON, or a gtest
log holding it) when ZENDNNL_GRP_MATMUL_SCHEMA names one."""

import json
import os
import re
import unittest

from grp_matmul_tuning import config as C
from grp_matmul_tuning import export as EX
from grp_matmul_tuning import planlog as PL
from grp_matmul_tuning import settings as S
from grp_matmul_tuning.problems import REPO

SRC = os.path.join(REPO, "zendnnl", "src", "lowoha_operators", "matmul", "group_matmul", "multi_expert",
                   "ntile_flat_parallel")
CONFIG_CPP = os.path.join(SRC, "ntile_flat_parallel_config.cpp")
PLANNER_CPP = os.path.join(SRC, "planner", "gmm_planner.cpp")
ENTRY = re.compile(r'\{\s*"(\w+)",\s*setting::\w+,\s*scope::(\w+),\s*([^,]+),\s*([^,]+),\s*(true|false),\s*'
                   r'(nullptr|"[^"]*"),\s*"([^"]*)"')


def _number(text):
    text = text.strip()
    if "<<" in text:
        a, b = text.split("<<")
        return int(a) << int(b)
    return float(text)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@unittest.skipUnless(os.path.exists(CONFIG_CPP) and os.path.exists(PLANNER_CPP), "no library sources")
class TestSources(unittest.TestCase):
    def test_the_settings_table(self):
        src = _read(CONFIG_CPP)
        table = src[src.index("kSettings[] = {"):]
        got = [(m[0], m[1], _number(m[2]), _number(m[3]), m[4] == "true",
                tuple(m[5].strip('"').split("|")) if m[5] != "nullptr" else (), m[6]) for m in ENTRY.findall(table)]
        mine = [(s.name, s.scope, s.lo, s.hi, s.integer, s.choices, s.builtin_text) for s in S.SETTINGS]
        self.assertEqual(got, mine)

    def test_the_filters_and_the_tuning_file(self):
        src = _read(CONFIG_CPP)
        shapes = re.search(r"kShapeNames\[kShapes\]\s*=\s*\{([^}]*)\}", src).group(1)
        self.assertEqual(tuple(re.findall(r'"(\w+)"', shapes)), C.SHAPE_FILTERS)
        self.assertIn('"none|silu|gelu|swiglu_oai"', src)
        self.assertEqual(re.search(r'kFileFormat\s*=\s*"([^"]+)"', src).group(1), EX.FORMAT)
        self.assertEqual(int(re.search(r"kFileVersion\s*=\s*(\d+)", src).group(1)), EX.VERSION)
        self.assertIn('"%s"' % EX.ENV_FILE, src)
        self.assertIn('"%s"' % C.ENV, src)
        hw = re.search(r"kHardwareFields\[\]\s*=\s*\{([^}]*)\}", src).group(1)
        self.assertEqual(sorted(re.findall(r'"(\w+)"', hw)), sorted(EX.HW_FIELDS))

    def test_the_plan_line(self):
        src = _read(PLANNER_CPP)
        start = src.rindex('"', 0, src.index(PL.TAG + " api="))
        fmt = "".join(re.findall(r'"([^"]*)"', src[start:src.index("source=%s cfg=") + 20]))
        fields = re.findall(r"(\w+)=%", fmt) + ["cfg"]
        self.assertEqual(fields[-11:-2], list(PL.QUEUE_FIELDS))
        for f in ("api", "fmt", "act", "phase", "E", "active", "topk", "tokens", "max_rows", "threads", "h", "i",
                  "source"):
            self.assertIn(f, fields)


def _schema():
    path = os.environ.get("ZENDNNL_GRP_MATMUL_SCHEMA")
    if not path:
        return None
    text = _read(path)
    if text.lstrip().startswith("{"):
        return json.loads(text)
    begin, end = text.find("BEGIN NTILE_FLAT_PARALLEL SCHEMA"), text.find("END NTILE_FLAT_PARALLEL SCHEMA")
    body = text[text.index("\n", begin) + 1:end] if 0 <= begin < end else text[text.find('{\n "'):]
    return json.loads(body[:body.rindex("}") + 1])


@unittest.skipUnless(os.environ.get("ZENDNNL_GRP_MATMUL_SCHEMA"), "ZENDNNL_GRP_MATMUL_SCHEMA names no dump")
class TestSchemaDump(unittest.TestCase):
    def test_the_dump_is_the_tuner_s(self):
        doc = _schema()
        self.assertEqual([(d["name"], d["scope"], d.get("min", 0), d.get("max", 0), d["integer"],
                           tuple(d.get("choices", ())), d["builtin"]) for d in doc["settings"]],
                         [(s.name, s.scope, s.lo, s.hi, s.integer, s.choices, s.builtin_text) for s in S.SETTINGS])
        self.assertEqual([f["name"] for f in doc["filters"]], list(C.FILTERS))
        self.assertEqual((doc["tuning_file"]["format"], doc["tuning_file"]["version"]), (EX.FORMAT, EX.VERSION))
        self.assertEqual(sorted(doc["hardware_fields"]), sorted(EX.HW_FIELDS))
        self.assertEqual(tuple(doc["plan_line"]["signature"]), PL.QUEUE_FIELDS)
        self.assertEqual(doc["plan_line"]["tag"], PL.TAG)


if __name__ == "__main__":
    unittest.main()
