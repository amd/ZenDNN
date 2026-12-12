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
defined constexpr, every file outside the weight formats' modules names formats exactly as often as its entry in the
baseline, a module of a weight format includes no file of another module nor of brgemm/, no file of the matmul
operators (lowoha_operators/matmul/, group matmul included) names a GGML format outside the formats' modules or a
flag of the machine model outside the module that declares it, the family key tests are of a suite the PR CI's tuner
step takes, and every test file of matmul_native is in its build file. Each check is also run on a planted
violation."""

import fnmatch
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_cases  # noqa: E402
from helpers import SCHEMA  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# The matmul operators, matmul_native among them, which the rules of the GGML formats' and the flags' names scan
# (their paths under it), and matmul_native's place in it.
TREE = "zendnnl/src/lowoha_operators/matmul/"
NATIVE = "matmul_native/"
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

# Where the CPU identity is read: the functions that detect it (with the match of a flag's CPUs, native_cpu_of),
# and the matching of a tuning file's hardware block.
IDENTITY_DETECTION = {"common/native_hw.cpp": ("cpuid_identity",),
                      "common/cost_model.cpp": ("native_cpuid_identity", "do_detect"),
                      "common/native_uarch_flag_desc.hpp": ("native_cpu_of",)}
IDENTITY_MATCHING = ("brgemm/planner/native_tuning_file.cpp", "brgemm/planner/native_tuning_file.hpp")
# The files that detect the machine (caches, topology, instruction sets), which call the identification
# instruction (the cpuid functions); the planner's model of the machine they build reads no identity.
CPUID_FILES = ("common/native_hw.cpp", "common/cost_model.cpp")
IDENTITY_FIELDS = r"(?:vendor|vendor_ebx|family|model|stepping)"

# A family module's folder (the family by its name): brgemm/families/<type>/, a GGML format's in the group ggml/.
FAMILY_DIR = r"brgemm/families/(?:ggml/)?(?!ggml/)(\w+)/"
# Where the weight formats are named: the formats' modules and registry and the headers of the format tables.
FORMAT_PLACES = ("formats/*", "common/native_format*.hpp")
# The names of formats (native_format_t::<fmt>; count, which is no format, aside) a file outside FORMAT_PLACES
# holds, exactly: code of one format outside its module, which the work on the formats moves into the modules or
# replaces by the descriptor's properties, lowering the entry with each name it removes.  A file without an entry
# holds none.  A decode (native_decode_t::<kind>) is a property of a descriptor, which code over the formats reads.
FORMAT_NAME_BASELINE = {
    "brgemm/planner/native_planner.hpp": 3,
    "brgemm/planner/native_tuning_file.hpp": 5,
    "common/native_block.hpp": 5,
    "common/native_pack.hpp": 1,
}
_FORMAT_NAME = re.compile(r"\bnative_format_t\s*::\s*(?!count\b)\w+")
# The GGML formats (native_ggml_t::<fmt>; none and count, which are no formats, aside) are named by no file of the
# matmul operators outside FORMAT_PLACES, and within matmul_native the mark of a GGML weight
# (pack_format::ggml_type) is read only by the registry of the GGML formats, through native_ggml_of: the code of a
# GGML format is in its module and its family's.  Outside matmul_native the mark is the operator's public field,
# which the unpack sets and the routes of matmul and group matmul read.  The id enum (native_types.hpp) lists the
# formats without ::, the one shared declaration the rule leaves to them.
GGML_MARK_READER = "formats/ggml/native_ggml_formats.hpp"
_GGML_NAME = re.compile(r"\bnative_ggml_t\s*::\s*(?!(?:none|count)\b)\w+")
_GGML_MARK = re.compile(r"\bggml_type\b")
# A flag of the machine model (native_uarch_flag_t::<flag>, count aside, and a module's descriptor,
# kNative<Flag>Flag) is named only in the folder of the module that declares it (the file that defines its
# descriptor) and by their registry; any other file of the matmul operators reads the registry
# (kNativeUarchFlags) or a predicate of the declaring module (native_int8_wide_dot).  The id enum lists the flags
# without ::, as for the GGML formats.
FLAG_REGISTRY = NATIVE + "brgemm/families/native_uarch_flags.hpp"
_FLAG_NAME = re.compile(r"\bnative_uarch_flag_t\s*::\s*(?!count\b)\w+|\bkNative\w+Flag\b")
_FLAG_DECL = re.compile(r"\bnative_uarch_flag_desc_t\s+(kNative\w+Flag)\s*=\s*\{\s*native_uarch_flag_t\s*::\s*(\w+)")
# The modules of the weight formats: a file of formats/<fmt>/ includes the shared code (common/), its own folder and
# the shared files of formats/ (formats/native_*), never another module's folder or a brgemm/ header.
_FORMAT_MODULE = re.compile(r"formats/(\w+)/")

_LITERALS = re.compile(r'//[^\n]*|/\*.*?\*/|(?<!\w)(?:u8|[uUL])?R"(?P<delim>[^()\\\s]{0,16})\(.*?\)(?P=delim)"'
                       r'|"(?:\\.|[^"\\\n])*"|\b\d(?:[\w.]|\'(?=\w))*|\'(?:\\.|[^\'\\\n])*\'', re.S)
_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"]+)[>"]', re.M)


def code(text, strings=False):
    """text with its comments blanked, and the contents of its string and character literals, raw strings among
    them, unless strings (the digit separators of a number, as in 1'000, open none); lines kept."""
    def blank(m):
        s = m.group(0)
        if s[0].isdigit():
            return s
        if m.group("delim") is not None:
            a, b = s.index("(") + 1, s.rindex(")")
            return s if strings else s[:a] + re.sub(r"[^\n]", " ", s[a:b]) + s[b:]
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
        m = re.match(FAMILY_DIR + r"\w+_keys\.hpp$", path)
        if m:
            for t in re.finditer(r"\bkNative\w+Keys\[\]\s*=\s*\{(.*?)\n\};", src.text(path), re.S):
                tables[m.group(1)] = (path, key.findall(t.group(1)))
    generic = re.search(r"\bkGenericKeys\[\]\s*=\s*\{(.*?)\n\};", src.text("brgemm/planner/native_config.cpp"), re.S)
    return tables, key.findall(generic.group(1)) if generic else []


def family_names(src):
    return sorted({m.group(1) for m in (re.match(FAMILY_DIR + r"[^/]+$", p) for p in src.paths()) if m})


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
            or re.match(FAMILY_DIR + r"\w+_(?:plan|cost)\.cpp$", p)]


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
    planning = re.compile(r"brgemm/planner/|" + FAMILY_DIR + r"\w+_(?:plan|cost)\.[ch]pp$")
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
            family = re.match(FAMILY_DIR + r"\w+_exec\.hpp$", target)
            if family and path != EXEC_GATHER and not re.match(
                    r"brgemm/families/(?:ggml/)?%s/\w+_exec\.cpp$" % family.group(1), path):
                out.append("%s: includes %s, the per-call code of a family (only %s and the family's exec TUs)" % (
                    path, target, EXEC_GATHER))
            if target == EXEC_GATHER and path != EXEC_TU:
                out.append("%s: includes %s (only %s)" % (path, EXEC_GATHER, EXEC_TU))
            if target == EXEC_CORE and path not in (EXEC_GATHER, EXEC_TU) and not re.match(
                    FAMILY_DIR + r"\w+_exec\.hpp$", path):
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


def format_name_breaks(src):
    """Every file outside FORMAT_PLACES names formats exactly as often as its entry in FORMAT_NAME_BASELINE (a file
    without one, never), comments and strings aside: more is a new name outside the modules, fewer a baseline that no
    longer counts the names left."""
    out = []
    paths = set(src.paths())
    for path in sorted(paths | set(FORMAT_NAME_BASELINE)):
        if any(fnmatch.fnmatchcase(path, p) for p in FORMAT_PLACES):
            continue
        names = [re.sub(r"\s+", "", n) for n in _FORMAT_NAME.findall(src.code(path))] if path in paths else []
        allowed = FORMAT_NAME_BASELINE.get(path, 0)
        if len(names) > allowed:
            out.append("%s: %d name%s of weight formats (%s), its baseline %d: the code of one format "
                       "belongs in its module (formats/<fmt>/), and code over the formats reads the properties of "
                       "their descriptors (native_format(F): geometry, decode, offset_bits, contract, cache) or "
                       "takes the format as a template parameter" % (
                           path, len(names), "" if len(names) == 1 else "s", ", ".join(sorted(set(names))), allowed))
        elif len(names) < allowed:
            out.append("%s: %d name%s of weight formats, its baseline %d: lower its entry in "
                       "FORMAT_NAME_BASELINE to %d%s" % (
                           path, len(names), "" if len(names) == 1 else "s", allowed, len(names),
                           " (remove it)" if not names else ""))
    return out


def ggml_name_breaks(tree):
    """No file of the matmul operators (tree, by path under TREE) outside FORMAT_PLACES names a GGML format
    (native_ggml_t::none and count aside), and no file of matmul_native but GGML_MARK_READER reads the mark of a GGML
    weight (pack_format::ggml_type), comments and strings aside."""
    out = []
    places = tuple(NATIVE + p for p in FORMAT_PLACES)
    for path in sorted(tree.paths()):
        text = tree.code(path)
        if not any(fnmatch.fnmatchcase(path, p) for p in places):
            names = sorted({re.sub(r"\s+", "", n) for n in _GGML_NAME.findall(text)})
            if names:
                out.append("%s: names GGML formats (%s): the code of a GGML format belongs in its module "
                           "(formats/ggml/<fmt>/) and its family's (brgemm/families/ggml/<fmt>/), which the problem's ggml "
                           "selects" % (path, ", ".join(names)))
        if path.startswith(NATIVE) and path != NATIVE + GGML_MARK_READER:
            for m in _GGML_MARK.finditer(text):
                out.append("%s:%d: reads pack_format::ggml_type: the mark of a GGML weight is read by native_ggml_of "
                           "(%s)" % (path, line_of(text, m.start()), GGML_MARK_READER))
    return out


def flag_declarations(tree):
    """{name: folder} of the flags of the machine model, each by its descriptor (kNative<Flag>Flag) and its id
    (native_uarch_flag_t::<flag>), the folder that of the file that defines the descriptor."""
    out = {}
    for path in tree.paths():
        for m in _FLAG_DECL.finditer(tree.code(path)):
            folder = path.rsplit("/", 1)[0] + "/"
            out[m.group(1)] = folder
            out["native_uarch_flag_t::" + m.group(2)] = folder
    return out


def flag_name_breaks(tree):
    """No file of the matmul operators (tree, by path under TREE) names a flag of the machine model outside the
    folder of the module that declares it and FLAG_REGISTRY, comments and strings aside; a name no module declares
    breaks the rule in any file."""
    out = []
    declared = flag_declarations(tree)
    for path in sorted(tree.paths()):
        if path == FLAG_REGISTRY:
            continue
        names = sorted({re.sub(r"\s+", "", n) for n in _FLAG_NAME.findall(tree.code(path))})
        foreign = [n for n in names if not path.startswith(declared.get(n, "\0"))]
        if foreign:
            out.append("%s: names flags of the machine model (%s) outside the module that declares them (%s): a flag "
                       "is read by the type whose module declares it, and other code reads their registry "
                       "(kNativeUarchFlags) or a predicate of that module" % (
                           path, ", ".join(foreign),
                           ", ".join(sorted({declared.get(n, "none") for n in foreign}))))
    return out


def format_module_include_breaks(src):
    """A file of a weight format's module (formats/<fmt>/) includes no file of another module's folder and no brgemm/
    header: a module depends on the shared code, its own files and the shared files of formats/ alone."""
    prefix = "lowoha_operators/matmul/matmul_native/"
    out = []
    for path in src.paths():
        own = re.match(r"formats/(\w+)/", path)
        if not own:
            continue
        for inc in _INCLUDE.findall(src.code(path, strings=True)):
            target = inc[len(prefix):] if inc.startswith(prefix) else ""
            other = _FORMAT_MODULE.match(target)
            if target.startswith("brgemm/") or (other and other.group(1) != own.group(1)):
                out.append("%s: includes %s: a module of a weight format includes the shared code (common/), its own "
                           "folder and the shared files of formats/" % (path, target))
    return out


class TestSourceRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.path.join(REPO, plan_cases.LIBRARY)
        if not os.path.isdir(root):
            raise unittest.SkipTest("the tuner outside its repository")
        cls.src = Sources(root)
        cls.tree = Sources(os.path.join(REPO, TREE))

    def planted(self, path, old, new, src=None):
        """The sources (src, matmul_native's when None) with old replaced by new in path's text (new alone for a
        path of no file)."""
        src = src or self.src
        if not os.path.isfile(os.path.join(src.root, path)):
            return Sources(src.root, {path: new})
        text = src.text(path)
        self.assertIn(old, text, path)
        return Sources(src.root, {path: text.replace(old, new, 1)})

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

    def test_the_weight_formats_are_named_in_their_modules(self):
        self.assertEqual(format_name_breaks(self.src), [])
        # The modules, the registry and the format tables name them freely, and a comment or a string names none.
        for path in ("formats/s4/s4_format.hpp", "formats/native_formats.hpp", "common/native_format_desc.hpp"):
            planted = self.planted(path, "namespace native {",
                                   "namespace native {\nconstexpr auto kPlanted = native_format_t::f16;")
            self.assertEqual(format_name_breaks(planted), [], path)
        planted = self.planted("brgemm/families/int8/int8_tile.cpp", "namespace native {",
                               'namespace native {\n// native_format_t::s4\nconst char *kPlanted = "native_format_t::'
                               's8";')
        self.assertEqual(format_name_breaks(planted), [])
        planted = self.planted("brgemm/families/int8/int8_tile.cpp", "namespace native {",
                               'namespace native {\nconst char *kPlanted = R"({"name":"native_format_t::s4"})";\n'
                               'const char *kOther = u8R"x(")native_format_t::s8")x";')
        self.assertEqual(format_name_breaks(planted), [])
        # A read of a descriptor's decode is no name of a format, nor is the count of the formats.
        planted = self.planted("brgemm/families/int8/int8_tile.cpp", "namespace native {",
                               "namespace native {\nconstexpr bool kPlanted = native_decode_t::byte_offset "
                               "!= native_decode_t::none;")
        self.assertEqual(format_name_breaks(planted), [])
        planted = self.planted("brgemm/families/int8/int8_tile.cpp", "namespace native {",
                               "namespace native {\nconstexpr size_t kPlanted = static_cast<size_t>("
                               "native_format_t::count);")
        self.assertEqual(format_name_breaks(planted), [])

    def test_the_ggml_formats_are_named_in_their_modules(self):
        self.assertEqual(ggml_name_breaks(self.tree), [])
        # The rule scans the matmul operators, group matmul and the unpack among them.
        paths = self.tree.paths()
        for path in ("group_matmul/common/grp_matmul_machine.cpp", "ggml_weight_unpack.cpp", "lowoha_matmul.cpp",
                     NATIVE + "native_matmul.cpp"):
            self.assertIn(path, paths)
        # The registry reads the mark, the modules name their formats, and "no GGML format" is named anywhere.
        self.assertTrue(_GGML_MARK.search(self.tree.code(NATIVE + GGML_MARK_READER)))
        for path in ("formats/ggml/q4_0/q4_0_format.hpp", "formats/ggml/q8_0/q8_0_format.hpp", "formats/ggml/q4_k/q4_k_format.hpp"):
            self.assertTrue(_GGML_NAME.search(self.tree.code(NATIVE + path)), path)
        self.assertIn("native_ggml_t::none", self.tree.code(NATIVE + "brgemm/planner/native_planner.hpp"))
        # The unpack sets the mark, the operator's public field, outside matmul_native.
        self.assertTrue(_GGML_MARK.search(self.tree.code("ggml_weight_unpack.cpp")))

    def test_the_flags_of_the_machine_model_are_named_in_their_modules(self):
        self.assertEqual(flag_name_breaks(self.tree), [])
        # Each flag is declared in its type's module, which names it, and the registry gathers it.
        declared = flag_declarations(self.tree)
        self.assertEqual(declared, {"kNativeInt8WideDotFlag": NATIVE + "brgemm/families/int8/",
                                    "native_uarch_flag_t::int8_wide_dot": NATIVE + "brgemm/families/int8/"})
        self.assertTrue(_FLAG_NAME.search(self.tree.code(NATIVE + "brgemm/families/int8/int8_uarch.hpp")))
        self.assertTrue(_FLAG_NAME.search(self.tree.code(FLAG_REGISTRY)))
        self.assertFalse(_FLAG_NAME.search("static_cast<size_t>(native_uarch_flag_t::count) kNativeUarchFlags"))
        # Group matmul reads the INT8 flag through the INT8 module's predicate.
        self.assertIn("native_int8_wide_dot", self.tree.code("group_matmul/common/grp_matmul_machine.cpp"))

    def test_a_format_module_includes_no_other_module(self):
        self.assertEqual(format_module_include_breaks(self.src), [])
        # The s4 and s8 modules share the rules of an INT8 source through a shared file of formats/.
        inc = '#include "lowoha_operators/matmul/matmul_native/formats/native_int8_source_route.hpp"'
        for path in ("formats/s4/s4_route.cpp", "formats/s8/s8_route.cpp"):
            self.assertIn(inc, self.src.text(path), path)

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
            (format_name_breaks, "brgemm/families/int8/int8_group_tile.cpp", "namespace native {",
             "namespace native {\nconstexpr bool kPlanted = native_format_t::s4 != native_format_t::s8;",
             "int8_group_tile.cpp: 2 names of weight formats (native_format_t::s4, native_format_t::s8), "
             "its baseline 0: the code of one format belongs in its module (formats/<fmt>/)"),
            (format_name_breaks, "brgemm/planner/native_planner.hpp",
             "bool f16() const { return is(native_format_t::f16); }",
             "bool f16() const { return is(native_format_t::f16); }\n    bool s4() const { return is(native_format_t "
             ":: s4); }", "native_planner.hpp: 4 names of weight formats"),
            (format_name_breaks, "brgemm/families/fp4/fp4_exec.hpp", "",
             "constexpr auto kFormat = native_format_t::s4;\n",
             "fp4_exec.hpp: 1 name of weight formats (native_format_t::s4), its baseline 0"),
            (format_name_breaks, "brgemm/families/fp4/fp4_sizes.hpp", "",
             "constexpr int kA = 1'000; constexpr auto kF = native_format_t::s4; constexpr int kB = 0x1'00;\n",
             "fp4_sizes.hpp: 1 name of weight formats (native_format_t::s4), its baseline 0"),
            (format_name_breaks, "brgemm/families/fp4/fp4_names.hpp", "",
             'const char *kName = R"x(native_format_t::s8)x"; constexpr auto kF = native_format_t::s4;\n',
             "fp4_names.hpp: 1 name of weight formats (native_format_t::s4), its baseline 0"),
            (format_name_breaks, "brgemm/kernel/native_decode.hpp", "namespace native {",
             "namespace native {\nconstexpr auto kPlanted = native_format_t::s8;",
             "native_decode.hpp: 1 name of weight formats (native_format_t::s8), its baseline 0"),
            (ggml_name_breaks, NATIVE + "brgemm/families/int8/int8_tile.cpp", "namespace native {",
             "namespace native {\nconstexpr bool kPlanted = native_ggml_t::q4_0 != native_ggml_t::none;",
             "int8_tile.cpp: names GGML formats (native_ggml_t::q4_0)"),
            (ggml_name_breaks, NATIVE + "brgemm/planner/native_planner.cpp", "namespace native {",
             "namespace native {\nbool planted(const matmul_params &p) { return p.packing.ggml_type == 2; }",
             "native_planner.cpp:"),
            (ggml_name_breaks, "group_matmul/common/grp_matmul_machine.cpp", "namespace grp_machine {",
             "namespace grp_machine {\nconstexpr auto kPlanted = native::native_ggml_t::q4_k;",
             "group_matmul/common/grp_matmul_machine.cpp: names GGML formats (native_ggml_t::q4_k)"),
            (flag_name_breaks, NATIVE + "common/cost_model.cpp", "namespace native {",
             "namespace native {\nconstexpr auto kPlanted = native_uarch_flag_t :: int8_wide_dot;",
             "cost_model.cpp: names flags of the machine model (native_uarch_flag_t::int8_wide_dot) outside the "
             "module that declares them (matmul_native/brgemm/families/int8/)"),
            (flag_name_breaks, NATIVE + "brgemm/planner/native_planner.cpp", "namespace native {",
             "namespace native {\nconstexpr auto kPlanted = kNativeInt8WideDotFlag.id;",
             "native_planner.cpp: names flags of the machine model (kNativeInt8WideDotFlag)"),
            (flag_name_breaks, NATIVE + "brgemm/families/bf16/bf16_plan.cpp", "namespace native {",
             "namespace native {\nbool planted(uint32_t f) { return native_has_flag(f, kNativeInt8WideDotFlag.id); }",
             "bf16_plan.cpp: names flags of the machine model (kNativeInt8WideDotFlag) outside the module that "
             "declares them"),
            (flag_name_breaks, "group_matmul/common/grp_matmul_machine.cpp",
             "native::native_int8_wide_dot(hw.uarch.flags)",
             "native::native_has_flag(hw.uarch.flags, native::kNativeInt8WideDotFlag.id)",
             "group_matmul/common/grp_matmul_machine.cpp: names flags of the machine model "
             "(kNativeInt8WideDotFlag)"),
            (flag_name_breaks, NATIVE + "brgemm/families/int8/int8_plan.cpp", "namespace native {",
             "namespace native {\nconstexpr auto kPlanted = kNativeInt8NarrowDotFlag;",
             "int8_plan.cpp: names flags of the machine model (kNativeInt8NarrowDotFlag) outside the module that "
             "declares them (none)"),
            (format_module_include_breaks, "formats/s4/s4_route.cpp", '#include "',
             '#include "lowoha_operators/matmul/matmul_native/formats/s8/s8_route.hpp"\n#include "',
             "formats/s4/s4_route.cpp: includes formats/s8/s8_route.hpp"),
            (format_module_include_breaks, "formats/s8/s8_format.hpp", '#include "',
             '#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan.hpp"\n#include "',
             "formats/s8/s8_format.hpp: includes brgemm/families/int8/int8_plan.hpp"),
            (identity_breaks, "brgemm/families/int8/int8_uarch.hpp", "namespace native {",
             "namespace native {\nconstexpr bool planted(const native_cpuid_identity_t &id) { return id.model > 0; }",
             "int8_uarch.hpp:"),
            (format_name_breaks, "common/native_pack.hpp", "native_format(native_format_t::s4)",
             "native_format(native_format_of_s4())",
             "native_pack.hpp: 0 names of weight formats, its baseline 1: lower its entry in "
             "FORMAT_NAME_BASELINE to 0 (remove it)"),
        ]
        for check, path, old, new, finding in cases:
            with self.subTest(check=check.__name__, path=path):
                src = self.tree if check in (ggml_name_breaks, flag_name_breaks) else None
                found = check(self.planted(path, old, new, src))
                self.assertEqual(len(found), 1, found)
                self.assertIn(finding, found[0])


if __name__ == "__main__":
    unittest.main()
