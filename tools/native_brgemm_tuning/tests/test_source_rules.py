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
"""The rules the family modules keep in the library's sources (matmul_native): the keys of a family's table carry
the family's prefix, the numerics header is the last include of every planning and cost TU and of no other file, only
planning code reaches the family table, only the looper's TU compiles the families' per-call code and the core's, no
code reads a CPU identity outside its detection and tuning-file matching, no object a header declares extern const is
defined constexpr, the family key tests are of a suite the PR CI's tuner step takes, and every test file of
matmul_native is in its build file. Each check is also run on a planted violation."""

import fnmatch
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_cases  # noqa: E402
from helpers import SCHEMA  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
KEY_TEST = "gtests/matmul_native/test_native_family_keys.cpp"
# The workflow of the PR CI and its step that runs the tuner's checks.
WORKFLOW = ".github/workflows/zendnnl_pr.yml"
TUNER_STEP = "Run native BRGEMM tuner tests"
# The gtests of matmul_native, whose CMakeLists.txt lists every test file.
GTESTS = "gtests/matmul_native/"

# Keys of a family's table without its prefix, and keys of the generic table with a family's prefix (read by
# every float family), named before the rule.
LEGACY_FAMILY_KEYS = {"bf16": ("sb_kib",), "int8": ("direct_store", "bias_in_dequant")}
LEGACY_GENERIC_KEYS = ("bf16_l2_pct", "bf16_copy_par_min", "bf16_alias", "bf16_alias_mr", "bf16_blocks_min_m")

NUMERICS = "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"
# The planner's TUs without planning or cost arithmetic.
NOT_PLANNING = ("brgemm/planner/native_config.cpp", "brgemm/planner/native_family_plan.cpp",
                "brgemm/planner/native_tuning_file.cpp")

# The header that gathers the families' per-call code (inline in their <type>_exec.hpp), and the one TU that
# includes it: another includer would compile a second copy of that code.
EXEC_GATHER = "brgemm/looper/native_family_exec.hpp"
# The core's per-call code, which the families' exec headers build on.
EXEC_CORE = "brgemm/looper/native_exec.hpp"
EXEC_TU = "brgemm/looper/native_brgemm_looper.cpp"

# Where the CPU identity is read: the functions that detect it, and the matching of a tuning file's hardware block.
IDENTITY_DETECTION = {"common/native_hw.cpp": ("cpuid_identity",),
                      "common/cost_model.cpp": ("native_cpuid_identity", "do_detect")}
IDENTITY_MATCHING = ("brgemm/planner/native_tuning_file.cpp", "brgemm/planner/native_tuning_file.hpp")
# The files that detect the machine (caches, topology, instruction sets), which call the identification
# instruction (the cpuid functions); the planner's model of the machine they build reads no identity.
CPUID_FILES = ("common/native_hw.cpp", "common/cost_model.cpp")
IDENTITY_FIELDS = r"(?:vendor|vendor_ebx|family|model|stepping)"

_LITERALS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"]+)[>"]', re.M)


def code(text, strings=False):
    """text with its comments blanked, and the contents of its string and character literals unless strings;
    lines kept."""
    def blank(m):
        s = m.group(0)
        if s[0] in "\"'":
            return s if strings else s[0] + re.sub(r"[^\n]", " ", s[1:-1]) + s[-1]
        return re.sub(r"[^\n]", " ", s)
    return _LITERALS.sub(blank, text)


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def bodies(text, name):
    """The spans of the definitions of the functions named name in code text, their bodies included."""
    out = []
    for m in re.finditer(r"\b%s\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{" % re.escape(name), text):
        depth = 0
        for i in range(m.end() - 1, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                out.append((m.start(), i + 1))
                break
    return out


class Sources:
    """The C++ files of matmul_native by their path under it, with planted texts in place of (or beside) them."""

    def __init__(self, root, planted=None):
        self.root = root
        self.planted = dict(planted or {})

    def paths(self):
        out = set(self.planted)
        for d, _, names in os.walk(self.root):
            out.update(os.path.relpath(os.path.join(d, n), self.root).replace(os.sep, "/") for n in names
                       if n.endswith((".cpp", ".hpp", ".h")))
        return sorted(out)

    def text(self, path):
        if path in self.planted:
            return self.planted[path]
        with open(os.path.join(self.root, path), encoding="utf-8") as f:
            return f.read()

    def code(self, path, strings=False):
        return code(self.text(path), strings)


def family_tables(src):
    """{family: (path, the names of its table's keys)} of every family module's key table, and the generic
    table's names."""
    key = re.compile(r'\{\s*\d+\s*,\s*\{\s*"(\w+)"')
    tables = {}
    for path in src.paths():
        m = re.match(r"brgemm/families/(\w+)/\w+_keys\.hpp$", path)
        if m:
            for t in re.finditer(r"\bkNative\w+Keys\[\]\s*=\s*\{(.*?)\n\};", src.text(path), re.S):
                tables[m.group(1)] = (path, key.findall(t.group(1)))
    generic = re.search(r"\bkGenericKeys\[\]\s*=\s*\{(.*?)\n\};", src.text("brgemm/planner/native_config.cpp"), re.S)
    return tables, key.findall(generic.group(1)) if generic else []


def family_names(src):
    return sorted({p.split("/")[2] for p in src.paths() if p.startswith("brgemm/families/") and p.count("/") == 3})


def key_prefix_breaks(src):
    """A family's keys carry its prefix (<type>_, or cm_<type>_ for an input of the cost model) and the generic
    keys carry none, but the legacy names."""
    out = []
    tables, generic = family_tables(src)
    families = family_names(src)
    for family, (path, names) in sorted(tables.items()):
        for name in names:
            if not name.startswith((family + "_", "cm_" + family + "_")) and name not in LEGACY_FAMILY_KEYS.get(
                    family, ()):
                out.append("%s: key %s of the %s table carries no prefix %s_ or cm_%s_" % (
                    path, name, family, family, family))
    for name in generic:
        prefixed = [f for f in families if name.startswith((f + "_", "cm_" + f + "_"))]
        if prefixed and name not in LEGACY_GENERIC_KEYS:
            out.append("brgemm/planner/native_config.cpp: generic key %s carries the prefix of %s" % (
                name, prefixed[0]))
    return out


def planning_tus(src):
    """The planning and cost TUs: the planner's but NOT_PLANNING, the family modules' plan and cost files, and the
    machine's cost model."""
    return [p for p in src.paths() if p == "common/cost_model.cpp"
            or (p.startswith("brgemm/planner/") and p.endswith(".cpp") and p not in NOT_PLANNING)
            or re.match(r"brgemm/families/\w+/\w+_(?:plan|cost)\.cpp$", p)]


def numerics_breaks(src):
    """native_numerics.hpp is the last include of each planning and cost TU, and no other file includes it.  The
    include checks follow the library's include paths from lowoha_operators/, the convention of its sources."""
    out = []
    tus = set(planning_tus(src))
    for path in src.paths():
        includes = _INCLUDE.findall(src.code(path, strings=True))
        if path in tus:
            if not includes or includes[-1] != NUMERICS:
                out.append("%s: a planning or cost TU whose last include is %s, not native_numerics.hpp" % (
                    path, includes[-1] if includes else "none"))
        elif NUMERICS in includes:
            what = "a header" if path.endswith((".hpp", ".h")) else "not a planning or cost TU"
            out.append("%s: includes native_numerics.hpp (%s)" % (path, what))
    return out


def family_table_breaks(src):
    """Only planning code reaches the family table: no file but the planner's and a module's plan and cost files
    includes native_family_plan.hpp, itself or through another header."""
    prefix = "lowoha_operators/matmul/matmul_native/"
    includers = {}
    for path in src.paths():
        for i in _INCLUDE.findall(src.code(path, strings=True)):
            if i.startswith(prefix):
                includers.setdefault(i[len(prefix):], []).append(path)
    reach, todo = set(), ["brgemm/planner/native_family_plan.hpp"]
    while todo:
        for path in includers.get(todo.pop(), ()):
            if path not in reach:
                reach.add(path)
                todo.append(path)
    planning = re.compile(r"brgemm/planner/|brgemm/families/\w+/\w+_(?:plan|cost)\.[ch]pp$")
    return ["%s: reaches native_family_plan.hpp (the planner's family table)" % p for p in sorted(reach)
            if not planning.match(p)]


def exec_header_breaks(src):
    """A family's <type>_exec.hpp is included only by EXEC_GATHER and the family's own exec TUs, EXEC_GATHER only by
    EXEC_TU, and the core's per-call code (EXEC_CORE) only by the families' exec headers, EXEC_GATHER and EXEC_TU; the
    partition and the planner take the families' traits from native_family_traits.hpp."""
    prefix = "lowoha_operators/matmul/matmul_native/"
    out = []
    for path in src.paths():
        for inc in _INCLUDE.findall(src.code(path, strings=True)):
            target = inc[len(prefix):] if inc.startswith(prefix) else ""
            family = re.match(r"brgemm/families/(\w+)/\w+_exec\.hpp$", target)
            if family and path != EXEC_GATHER and not re.match(
                    r"brgemm/families/%s/\w+_exec\.cpp$" % family.group(1), path):
                out.append("%s: includes %s, the per-call code of a family (only %s and the family's exec TUs)" % (
                    path, target, EXEC_GATHER))
            if target == EXEC_GATHER and path != EXEC_TU:
                out.append("%s: includes %s (only %s)" % (path, EXEC_GATHER, EXEC_TU))
            if target == EXEC_CORE and path not in (EXEC_GATHER, EXEC_TU) and not re.match(
                    r"brgemm/families/\w+/\w+_exec\.hpp$", path):
                out.append("%s: includes %s, the core's per-call code (only the families' exec headers, %s and %s)" % (
                    path, EXEC_CORE, EXEC_GATHER, EXEC_TU))
    return out


def tuner_step_filter(workflow):
    """The gtest filter of the PR CI's tuner step (TUNER_STEP of the workflow's text)."""
    step = workflow.split("- name: %s\n" % TUNER_STEP, 1)[1].split("\n    - name: ", 1)[0]
    return re.search(r"--gtest_filter='([^']*)'", step).group(1)


def filter_takes(gtest_filter, name):
    """Whether a gtest filter (positive patterns, then after a '-' the negative ones, each list ':'-separated) takes
    the test of that full name."""
    positive, _, negative = gtest_filter.partition("-")

    def matches(patterns):
        return any(fnmatch.fnmatchcase(name, p) for p in patterns.split(":") if p)
    return matches(positive or "*") and not matches(negative)


def unlisted_gtests(cmake, files):
    """The test files under GTESTS (paths under it) that its CMakeLists.txt (text) does not list."""
    listed = set(re.findall(r"\$\{CMAKE_CURRENT_SOURCE_DIR\}/([\w./-]+\.cpp)", re.sub(r"#[^\n]*", "", cmake)))
    return ["%s%s: not listed in %sCMakeLists.txt" % (GTESTS, f, GTESTS) for f in sorted(files) if f not in listed]


def key_test_suite_breaks(test, workflow):
    """Each test of the key isolation (KEY_TEST's text) is one the PR CI's tuner step takes by its filter."""
    gtest_filter = tuner_step_filter(workflow)
    names = re.findall(r"^[ \t]*TEST(?:_F|_P)?\(\s*(\w+)\s*,\s*(\w+)\s*\)", code(test), re.M)
    return ["%s: %s.%s is not taken by the tuner step's filter %s" % (KEY_TEST, suite, name, gtest_filter)
            for suite, name in names if not filter_takes(gtest_filter, "%s.%s" % (suite, name))]


def identity_reads(text):
    """The positions in code text that read a CPU identity: its fields through native_hw() or an object of
    native_hw_t or native_cpuid_identity_t (or one bound to native_hw()), native_cpuid_identity(), the platform's
    CPU family or model, and the cpuid functions.  The objects are collected by name per file, not per scope, a
    convention the sources keep."""
    names = set(re.findall(r"\bnative_(?:hw|cpuid_identity)_t\s*(?:const\s*)?[&*]?\s*(\w+)", text))
    names |= set(re.findall(r"\b(\w+)\s*=\s*native_hw\(\)\s*;", text))
    patterns = [r"\bnative_hw\(\)\s*\.\s*%s\b" % IDENTITY_FIELDS, r"(?<!_t )\bnative_cpuid_identity\s*\(",
                r"\bget_cpu_\w+", r"\bcpu_(?:family|model|vendor)\b"]
    if names:
        patterns.append(r"\b(?:%s)\s*(?:\.|->)\s*%s\b" % ("|".join(sorted(names)), IDENTITY_FIELDS))
    cpuid = [r"\b(?:zendnnl_)?cpuid(?:_count)?\s*\(", r"\b__(?:get_)?cpuid\w*"]
    return [(m.start(), p in cpuid) for p in patterns + cpuid for m in re.finditer(p, text)]


def identity_breaks(src):
    """No code reads a CPU identity but its detection (IDENTITY_DETECTION) and tuning-file matching; the cpuid
    functions only in the files that detect the machine."""
    out = []
    for path in src.paths():
        if path in IDENTITY_MATCHING:
            continue
        text = src.code(path)
        allowed = [s for name in IDENTITY_DETECTION.get(path, ()) for s in bodies(text, name)]
        for pos, cpuid in identity_reads(text):
            if any(a <= pos < b for a, b in allowed) or (cpuid and path in CPUID_FILES):
                continue
            out.append("%s:%d: reads a CPU identity: %s" % (path, line_of(text, pos), text[pos:pos + 40].split(
                "\n")[0].strip()))
    return out


def extern_constexpr_breaks(src):
    """No object a header declares extern const is defined constexpr: MSVC gives a constexpr object internal
    linkage (without /Zc:externConstexpr), so the other TUs would not link to it."""
    declared = {}
    for path in src.paths():
        if path.endswith((".hpp", ".h")):
            for m in re.finditer(r"\bextern\s+const\s+[\w:<>,\s*&]+?\b(\w+)\s*(?:\[[^\]]*\])?\s*;", src.code(path)):
                declared[m.group(1)] = path
    out = []
    if not declared:
        return out
    names = "|".join(sorted(declared))
    for path in src.paths():
        text = src.code(path)
        for m in re.finditer(r"\bconstexpr\b[^;{}()=]*?\b(%s)\s*(?:\[[^\]]*\])?\s*(?:=|\{)" % names, text):
            out.append("%s:%d: %s, declared extern const in %s, is defined constexpr" % (
                path, line_of(text, m.start()), m.group(1), declared[m.group(1)]))
    return out


class TestSourceRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.path.join(REPO, plan_cases.LIBRARY)
        if not os.path.isdir(root):
            raise unittest.SkipTest("the tuner outside its repository")
        cls.src = Sources(root)

    def planted(self, path, old, new):
        """The sources with old replaced by new in path's text (new alone for a path of no file)."""
        if not os.path.isfile(os.path.join(self.src.root, path)):
            return Sources(self.src.root, {path: new})
        text = self.src.text(path)
        self.assertIn(old, text, path)
        return Sources(self.src.root, {path: text.replace(old, new, 1)})

    def test_the_keys_of_a_family_carry_its_prefix(self):
        self.assertEqual(key_prefix_breaks(self.src), [])
        # The tables hold every key of the schema, each once.
        tables, generic = family_tables(self.src)
        names = generic + [n for _, keys in tables.values() for n in keys]
        self.assertEqual(sorted(names), sorted(k.name for k in SCHEMA.keys))
        self.assertEqual(sorted(tables), sorted(f for f, m in plan_cases.FAMILY_MODULE.items() if m.KEYS))

    def test_each_family_table_is_mirrored_and_isolated(self):
        # The tuner's family modules hold the keys of the library's tables, and the key isolation gtest takes
        # every table.
        tables, _ = family_tables(self.src)
        for family, (_, names) in tables.items():
            self.assertEqual(tuple(names), plan_cases.FAMILY_MODULE[family].KEYS, family)
        with open(os.path.join(REPO, KEY_TEST), encoding="utf-8") as f:
            listed = set(re.findall(r"\bnat::(kNative\w+Keys)\b", f.read()))
        for path, _ in tables.values():
            for t in re.findall(r"\b(kNative\w+Keys)\[\]", self.src.text(path)):
                self.assertIn(t, listed, "%s does not take %s" % (KEY_TEST, t))
        # The plans the keys of a family may change besides its own are those of the families that build on it.
        with open(os.path.join(REPO, KEY_TEST), encoding="utf-8") as f:
            body = re.search(r"bool may_change\([^)]*\)\s*\{(.*?)\n\}", f.read(), re.S).group(1)
        pairs = set(re.findall(r'keys == "(\w+)" && plans == "(\w+)"', body))
        self.assertEqual(pairs, {(b, f) for f, m in plan_cases.FAMILY_MODULE.items() for b in m.BUILDS_ON})

    def test_the_numerics_header_ends_the_includes_of_the_planning_and_cost_tus(self):
        self.assertEqual(numerics_breaks(self.src), [])
        tus = planning_tus(self.src)
        for tu in ("brgemm/planner/native_planner.cpp", "brgemm/families/bf16/bf16_plan.cpp",
                   "brgemm/families/int8/int8_cost.cpp", "common/cost_model.cpp"):
            self.assertIn(tu, tus)

    def test_only_planning_code_reaches_the_family_table(self):
        self.assertEqual(family_table_breaks(self.src), [])

    def test_only_the_looper_compiles_the_per_call_code_of_the_families(self):
        self.assertEqual(exec_header_breaks(self.src), [])

    def test_no_code_reads_a_cpu_identity_outside_detection_and_matching(self):
        self.assertEqual(identity_breaks(self.src), [])
        # The detection and the matching do read it.
        for path in list(IDENTITY_DETECTION) + list(IDENTITY_MATCHING[:1]):
            self.assertTrue(identity_reads(self.src.code(path)), path)

    def test_no_object_declared_extern_const_is_defined_constexpr(self):
        self.assertEqual(extern_constexpr_breaks(self.src), [])

    def test_every_test_file_of_the_gtests_is_built(self):
        # A test file under GTESTS (families/ included) is in its CMakeLists.txt, or it would never run.
        root = os.path.join(REPO, GTESTS)
        files = [os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/")
                 for d, _, names in os.walk(root) for n in names if n.endswith(".cpp")]
        with open(os.path.join(root, "CMakeLists.txt"), encoding="utf-8") as f:
            cmake = f.read()
        self.assertEqual(unlisted_gtests(cmake, files), [])
        self.assertIn("families/test_native_cost_model_bf16.cpp", files)
        new = "families/test_native_tuning_rules_bf16.cpp"
        self.assertEqual(unlisted_gtests(cmake, files + [new]),
                         ["%s%s: not listed in %sCMakeLists.txt" % (GTESTS, new, GTESTS)])
        listed = "    ${CMAKE_CURRENT_SOURCE_DIR}/families/test_native_cost_model_bf16.cpp\n"
        self.assertIn(listed, cmake)
        self.assertEqual(len(unlisted_gtests(cmake.replace(listed, "    # " + listed.strip() + "\n"), files)), 1)

    def test_the_family_key_tests_run_in_the_pr_tuner_step(self):
        # The PR CI takes the key isolation tests by their suite: each test of KEY_TEST is one the gtest filter of
        # its tuner step takes; a test of another suite, or a narrower filter, fails.
        with open(os.path.join(REPO, KEY_TEST), encoding="utf-8") as f:
            test = f.read()
        with open(os.path.join(REPO, WORKFLOW), encoding="utf-8") as f:
            workflow = f.read()
        self.assertEqual(key_test_suite_breaks(test, workflow), [])
        self.assertEqual(len(re.findall(r"^TEST\(", code(test), re.M)), 2)
        old = "TEST(NativeConfigSchema, FamilyKeysChangePlansOfTheirFamily)"
        self.assertIn(old, test)
        found = key_test_suite_breaks(test.replace(old, "TEST(NativeFamilyKeys, ChangePlansOfTheirFamily)"), workflow)
        self.assertEqual(len(found), 1, found)
        self.assertIn("NativeFamilyKeys.ChangePlansOfTheirFamily is not taken", found[0])
        narrowed = workflow.replace("--gtest_filter='NativeConfigSchema.*:",
                                    "--gtest_filter='NativeConfigSchema.Schema*:")
        self.assertNotEqual(narrowed, workflow)
        self.assertEqual(len(key_test_suite_breaks(test, narrowed)), 2)
        self.assertEqual(len(key_test_suite_breaks(test, workflow.replace("Table' ", "Table:-*FamilyKeys*' "))), 2)

    def test_each_check_fails_on_a_planted_violation(self):
        bf16_keys = "brgemm/families/bf16/bf16_keys.hpp"
        end = self.src.text(bf16_keys).split("kNativeBf16Keys[] = {", 1)[1].split("\n};", 1)[0]
        cases = [
            (key_prefix_breaks, bf16_keys, end, end + '\n        {80, {"narrow_rows", '
             "native_key_type_t::int32, 0, 1, 1, false}},", "narrow_rows of the bf16 table"),
            (key_prefix_breaks, "brgemm/planner/native_config.cpp", '{29, {"copy_block"',
             '{80, {"int8_rows", key_type::int32, 0, 1, 1, false}},\n        {29, {"copy_block"',
             "generic key int8_rows"),
            (numerics_breaks, "brgemm/families/int4/int4_plan.cpp",
             '#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"', "",
             "int4_plan.cpp: a planning or cost TU"),
            (numerics_breaks, "brgemm/families/bf16/bf16_plan.cpp", "native_numerics.hpp\"",
             'native_numerics.hpp"\n#include <vector>', "whose last include is vector"),
            (numerics_breaks, "brgemm/families/fp8/fp8_plan.cpp", "", '#include <cmath>\n', "fp8_plan.cpp"),
            (numerics_breaks, "brgemm/families/bf16/bf16_plan.hpp", '#include "',
             '#include "%s"\n#include "' % NUMERICS, "bf16_plan.hpp: includes native_numerics.hpp (a header)"),
            (numerics_breaks, "brgemm/families/f16/f16_exec.cpp", '#include "',
             '#include "%s"\n#include "' % NUMERICS, "(not a planning or cost TU)"),
            (family_table_breaks, "brgemm/looper/native_partition.cpp", '#include "',
             '#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"\n#include "',
             "native_partition.cpp: reaches native_family_plan.hpp"),
            (exec_header_breaks, "brgemm/looper/native_partition.cpp", '#include "',
             '#include "lowoha_operators/matmul/matmul_native/%s"\n#include "' % EXEC_GATHER,
             "native_partition.cpp: includes brgemm/looper/native_family_exec.hpp"),
            (exec_header_breaks, "brgemm/families/int8/int8_tile.cpp", '#include "',
             '#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_exec.hpp"\n#include "',
             "int8_tile.cpp: includes brgemm/families/bf16/bf16_exec.hpp"),
            (exec_header_breaks, "brgemm/looper/native_partition.cpp", '#include "',
             '#include "lowoha_operators/matmul/matmul_native/%s"\n#include "' % EXEC_CORE,
             "native_partition.cpp: includes brgemm/looper/native_exec.hpp, the core's per-call code"),
            (identity_breaks, "common/native_hw.cpp", "u.physical_cores =",
             "if (hw.model == 7) u.l2_bytes = 0;\n    u.physical_cores =", "native_hw.cpp"),
            (identity_breaks, "brgemm/families/int8/int8_plan.cpp", "namespace native {",
             "namespace native {\nconst bool kOne = native_hw().family == 7;", "int8_plan.cpp"),
            (identity_breaks, "brgemm/families/bf16/bf16_plan.cpp", "namespace native {",
             "namespace native {\nbool one() { const auto &h = native_hw(); return h.vendor[0] == 'T'; }",
             "bf16_plan.cpp"),
            (extern_constexpr_breaks, "brgemm/families/bf16/bf16_keys.cpp", "const native_key_field_t kNativeBf16",
             "constexpr native_key_field_t kNativeBf16", "kNativeBf16KeyFields, declared extern const"),
        ]
        for check, path, old, new, finding in cases:
            with self.subTest(check=check.__name__, path=path):
                found = check(self.planted(path, old, new))
                self.assertEqual(len(found), 1, found)
                self.assertIn(finding, found[0])


if __name__ == "__main__":
    unittest.main()
