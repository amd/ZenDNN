#!/usr/bin/env bash
# *******************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/
#
# Compare the builds made by run_clang_compiler_sweep.sh with each other. Each
# comparison changes one thing only, so every difference has a single cause,
# and checks that the two builds differ only in the ways that change implies:
#
#     link      static vs shared, for each compiler and build type
#     type      Debug, RelWithDebInfo, MinSizeRel and RelWithAssert vs
#               Release, for each compiler and library type
#     compiler  each Clang vs the reference Clang, for each library type and
#               build type
#     warnings  build warnings of each Clang vs the reference Clang
#
# For each build it collects:
#
#     cache     the top-level and inner zendnnl CMake caches: ZENDNNL_*
#               options, build type, compilers, compile and link flags, OpenMP
#     flags     compile flags (per language) and link flags of every
#               sub-project, from its build.ninja (ninja -t compdb)
#     install   the install tree, with a hash of every header
#     exports   the API exported by libzendnnl.so (shared builds): named,
#               non-template zendnnl functions and variables with strong
#               binding, and extern "C" symbols
#     needed    the shared libraries (DT_NEEDED) and RUNPATH of every
#               installed ELF binary
#     buildtype the CMAKE_BUILD_TYPE of every sub-project, the optimization
#               level, -g and -DNDEBUG of every compile command, and whether
#               the installed zendnnl library and gtests carry debug info
#
# Build directory, source directory, the Clang major version in driver names
# (clang-16, clang++-16) and LLVM install paths, and the version of the GCC
# installation whose libstdc++ Clang uses, are masked first. So are the
# compiler paths (<CC>, <CXX>) and the folders of the compiler's own runtime
# libraries (as clang++ -print-file-name reports them): a library path there
# becomes <RTDIR>/<name>, and a RUNPATH entry for one is dropped, since a
# Clang outside the system paths needs it to find its own libomp.
#
# Each build is checked to be the build type its folder names ("buildtype"):
#
#     - ZENDNNL_BUILD_TYPE, and the CMAKE_BUILD_TYPE of zendnnl, examples and
#       benchdnn, is the build type; aocldlp, aoclutils, onednn and fbgemm
#       are Release in every build type
#     - every zendnnl, examples and benchdnn compile command has the build
#       type's flags: Release -O3 and -DNDEBUG without -g, RelWithDebInfo
#       -O2, -g and -DNDEBUG, Debug -g without -O or -DNDEBUG, MinSizeRel
#       -Os and -DNDEBUG without -g, RelWithAssert -O3 without -g or
#       -DNDEBUG (the last flag of each kind counts)
#     - the installed libzendnnl and gtests carry debug info (.debug_info) in
#       Debug and RelWithDebInfo builds, and none in the other builds
#     - the installed zendnnl CMake config is zendnnl_targets-<type>.cmake
#
# Each build is also checked on its own ("single"):
#
#     - installed binaries use LLVM OpenMP (libomp) and libstdc++, not GNU
#       libgomp or LLVM's libc++ (Clang's defaults on Linux; the sweep does not
#       ask for libc++)
#     - the installed gtests, without LD_LIBRARY_PATH, loads libomp from the
#       building Clang and libstdc++ and libgcc_s from the GCC installation it
#       uses, not another copy (such as an older LLVM's libomp on the host)
#     - the expected libraries and the gtests binary are installed
#     - a shared build's gtests loads libzendnnl.so through a RUNPATH of
#       $ORIGIN/../zendnnl/lib, and a static build's does not load it at all
#
# Two builds made from different source are reported as SOURCE_DIFFERS: their
# differences are listed but not judged, since source changes show up too.
# Commits that differ only in scripts/, docs/ or *.md count as the same source.
# Builds with uncommitted source changes match only at the same commit with the
# same hash of those changes (source_diff, which the run script records).
#
# USAGE:
#
#     scripts/compiler_sweep/clang/compare_clang_compiler_sweep_builds.sh [-c|--compilers LIST]
#         [-r|--reference VER] [-o|--out DIR] [-n|--max-items N]
#
#     -c, --compilers LIST Clang major versions whose builds to compare, comma or
#                          space separated, e.g. 16 or 15,16 (default: all found)
#     -r, --reference VER  reference Clang, which must have complete builds
#                          (default: the oldest Clang found)
#     -o, --out DIR        report folder (default:
#                          <ZenDNN>/compiler_sweep_compare/<timestamp>)
#     -n, --max-items N    list at most N differences per comparison
#                          (default: all)
#
# Builds are the build-clang-<link>-<type>-<ver> folders under <ZenDNN>. One whose
# inner zendnnl build was never configured (a dependency failed to build) or
# that installed no gtests (a failed build) is listed as SKIPPED and not
# compared. The commit and build log of each build
# are read from its sweep_build_info.txt, or else from the newest matching logs
# under <ZenDNN>/compiler_sweep_logs, and the compilers from its cc= and cxx=
# lines. Needs python3, ninja (NINJA, default: ninja on PATH), readelf, nm and
# ldd, and the compilers that made the builds.
#
# OUTPUT:
#
#     <out>/summary.tsv        one row per comparison, build type check and
#                              single-build check
#     <out>/report.txt         every comparison with its unexpected differences
#     <out>/diffs/<group>_<a>_vs_<b>.tsv
#                              every difference of one comparison, expected and
#                              unexpected
#     <out>/facts/<label>/     the collected facts of each build
#
# Exit code: 0 if everything passed (WARN allowed), 1 if anything failed, 2 if
# nothing failed but some pairs were built from different commits.
# *******************************************************************************

set -u

ZENDNN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_ROOT="${ZENDNN_DIR}/compiler_sweep_logs"
NINJA="${NINJA:-$(command -v ninja 2>/dev/null)}"
REFERENCE=""
COMPILERS=""
OUT_DIR=""
MAX_ITEMS=0
BUILD_TYPES=(release debug relwithdebinfo minsizerel relwithassert)

usage() {
  cat <<EOF
usage: $(basename "$0") [-c|--compilers LIST] [-r|--reference VER] [-o|--out DIR] [-n|--max-items N]

  -c, --compilers LIST Clang major versions whose builds to compare, e.g. 16 or 15,16
                       (default: all found)
  -r, --reference VER  reference Clang (default: the oldest Clang found)
  -o, --out DIR        report folder (default: <ZenDNN>/compiler_sweep_compare/<timestamp>)
  -n, --max-items N    list at most N differences per comparison (default: all)
  -h, --help           show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    -c|--compilers|-r|--reference|-o|--out|-n|--max-items)
      [ "$#" -ge 2 ] || { echo "error: $1 needs a value" >&2; usage >&2; exit 1; }
      case "$1" in
        -c|--compilers) COMPILERS+=" ${2//,/ }" ;;
        -r|--reference) REFERENCE="$2" ;;
        -o|--out) OUT_DIR="$2" ;;
        *) MAX_ITEMS="$2" ;;
      esac
      shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 1 ;;
  esac
done
[ -z "${REFERENCE}" ] || [[ "${REFERENCE}" =~ ^[0-9]+$ ]] \
  || { echo "error: bad reference Clang '${REFERENCE}' (expected e.g. 16)" >&2; exit 1; }
for v in ${COMPILERS}; do
  [[ "${v}" =~ ^[0-9]+$ ]] || { echo "error: bad Clang version '${v}' (expected e.g. 16)" >&2; exit 1; }
done
[[ "${MAX_ITEMS}" =~ ^[0-9]+$ ]] || { echo "error: bad --max-items '${MAX_ITEMS}' (expected a number)" >&2; exit 1; }
for tool in python3 readelf nm ldd; do
  command -v "${tool}" > /dev/null 2>&1 || { echo "error: ${tool} not found" >&2; exit 1; }
done
[ -n "${NINJA}" ] && [ -x "${NINJA}" ] || { echo "error: ninja not found (set NINJA)" >&2; exit 1; }
OUT_DIR="${OUT_DIR:-${ZENDNN_DIR}/compiler_sweep_compare/$(date +%Y%m%d_%H%M%S)}"
case "${OUT_DIR}" in /*) ;; *) OUT_DIR="${PWD}/${OUT_DIR}" ;; esac
SUMMARY="${OUT_DIR}/summary.tsv"
REPORT="${OUT_DIR}/report.txt"
STATUS_FAIL=0
STATUS_SRC=0

# --------------------------------------------------------------------------
# Expected differences, per comparison, as extended regular expressions
# matched against "<category> <key>". Anything else is unexpected.

# Static and shared builds link different libraries into gtests and install a
# different zendnnl library; only the shared one has exports, and only it is
# compiled with ZENDNNL_DLL (zendnnl/src/CMakeLists.txt).
EXPECTED_link=(
  '^cache (top|zendnnl) ZENDNNL_LIB_BUILD_(ARCHIVE|SHARED):'
  '^flags [^ ]+ (C|CXX) (-fPIC|-DZENDNNL_DLL|-D[A-Za-z_]*_EXPORTS)$'
  '^flags [^ ]+ LINK '
  '^install file zendnnl/lib/libzendnnl(_archive)?\.(a|so(\.[0-9]+)*)$'
  '^install file zendnnl/lib/cmake/'
  '^exports '
  '^needed '
)
EXPECTED_type=(
  '^cache (top|zendnnl) (CMAKE_BUILD_TYPE|ZENDNNL_BUILD_TYPE):'
  '^flags [^ ]+ (C|CXX|ASM) (-O[0-3sg]?|-Ofast|-g[0-9]?|-DNDEBUG)$'
  '^flags [^ ]+ LINK (-O[0-3sg]?|-g[0-9]?|-DNDEBUG)$'
  '^install file .*-(release|debug|relwithdebinfo|minsizerel|relwithassert|noconfig)\.cmake$'
)
# aocldlp compiles its zen kernels with the newest -march=znverN the compiler
# accepts, or with an older one plus the missing ISA flags
# (cmake/dlp_compiler_flags_linux.cmake), so the flags follow the compiler.
# CMake leaves out -std=<standard> when the compiler's default already meets a
# target's C/CXX_STANDARD (Clang 16 and later default to C++17), so whether the
# flag appears depends on the compiler.
# Distribution clang links libomp by its versioned soname (Ubuntu's clang-14:
# libomp.so.5), upstream LLVM by libomp.so.
EXPECTED_compiler=(
  '^flags aocldlp (C|CXX) (-march=znver[0-9]+|-m(avx2?|fma|vaes|gfni|vpclmulqdq|avx512[a-z0-9]*))$'
  '^flags [^ ]+ (C|CXX) -std=(c|gnu)(\+\+)?[0-9a-z]+$'
  '^needed [^ ]+ libomp\.so(\.[0-9]+)?$'
)

# Sub-projects the superbuild configures with ZENDNNL_BUILD_TYPE, and those
# built as Release whatever it is (cmake/ExternProj*.cmake; aoclutils gets no
# build type and defaults to Release). gtest and json get no build type.
TYPED_PROJECTS=(zendnnl examples benchdnn)
RELEASE_PROJECTS=(aocldlp aoclutils onednn fbgemm)

# --------------------------------------------------------------------------
# helpers

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# Newest build log under LOG_ROOT that built build dir $1 (by name).
find_build_log() {
  local name="$1" f best="" best_t=0 t
  while IFS= read -r f; do
    head -n1 "${f}" 2>/dev/null | grep -qE -- "--build ${name}( |$)" || continue
    t="$(stat -c %Y "${f}")"
    if [ "${t}" -gt "${best_t}" ]; then best="${f}"; best_t="${t}"; fi
  done < <(find "${LOG_ROOT}" -name '*_build.log' 2>/dev/null)
  printf '%s' "${best}"
}

commit_of() { sed -n 's/^commit=//p' "${OUT_DIR}/facts/$1/info.txt"; }
short_commit() { case "$1" in *+dirty*) echo "${1:0:10}+${1#*+}" ;; *) echo "${1:0:10}" ;; esac; }

# commit_state <sweep_build_info.txt or env log>: the commit, with
# +dirty:<source_diff> for uncommitted source changes, or +dirty if changes
# were recorded without a source_diff (an older run script).
commit_state() {
  local c n d
  c="$(sed -n 's/^commit=//p' "$1" 2>/dev/null | head -n1)"
  [ -n "${c}" ] || return 0
  n="$(sed -n 's/^tracked_changes=//p' "$1" | tr -d ' ' | head -n1)"
  d="$(sed -n 's/^source_diff=//p' "$1" | tr -d ' ' | head -n1)"
  case "${d}" in
    none) echo "${c}" ;;
    ?*) echo "${c}+dirty:${d}" ;;
    *) case "${n}" in ''|0) echo "${c}" ;; *) echo "${c}+dirty" ;; esac ;;
  esac
}

# Commit states $1 and $2 build the same library: the commits are identical or
# differ only in scripts/, docs/ or *.md, and any uncommitted source changes
# have the same hash.
same_source() {
  case "$1 $2 " in *unknown*|*+dirty\ *|*:unknown\ *) return 1 ;; esac
  [ "$1" = "$2" ] && return 0
  case "$1$2" in *+dirty*) return 1 ;; esac
  git -C "${ZENDNN_DIR}" diff --quiet "$1" "$2" -- . \
    ':(exclude)scripts' ':(exclude)docs' ':(exclude)*.md' 2>/dev/null
}

# list_items <tsv> <max>: "<item> <kind> <a> <b>" rows, indented.
list_items() {
  if [ "$2" -eq 0 ]; then cat "$1"; else head -n "$2" "$1"; fi \
    | awk -F'\t' '{ printf "      %-9s %s", $2, $1
                    if ($2 == "changed") printf "   [%s | %s]", substr($3, 1, 60), substr($4, 1, 60)
                    printf "\n" }'
}

# The python helper: "collect" writes the facts of one build, "diff" compares
# the facts of two builds.
write_helper() {
  cat > "$1" <<'PYEOF'
import hashlib, json, os, re, shlex, subprocess, sys

FAMILY_MASKS = [
    (r'\b(clang|clang\+\+|clang-cpp|llvm-ar|llvm-nm|llvm-ranlib)-[0-9]+\b', r'\1-<VER>'),
    (r'/lib/llvm-[0-9]+\b', '/lib/llvm-<VER>'),
    (r'/lib/clang/[0-9]+\b', '/lib/clang/<VER>'),
    (r'/lib/gcc/x86_64-linux-gnu/[0-9]+\b', '/lib/gcc/x86_64-linux-gnu/<GCCVER>'),
    (r'/include/c\+\+/[0-9]+\b', '/include/c++/<GCCVER>'),
]
# Libraries whose folders are the compiler's runtime folders (<RTDIR>).
RUNTIME_LIBS = ('libstdc++.so', 'libomp.so')
CACHE_KEY = re.compile(r'^(ZENDNNL_\w+|CMAKE_BUILD_TYPE|CMAKE_(C|CXX)_COMPILER'
                       r'|CMAKE_(C|CXX)_FLAGS(_\w+)?|CMAKE_(EXE|SHARED|MODULE)_LINKER_FLAGS(_\w+)?'
                       r'|OpenMP_\w+)$')
HEADER_EXT = ('.h', '.hh', '.hpp', '.hxx', '.inc', '.inl', '.ipp')
SOURCE_EXT = ('.c', '.cc', '.cpp', '.cxx', '.c++', '.s', '.asm')
DRIVER = re.compile(r'^(cc|c\+\+|gcc|g\+\+|clang|clang\+\+)(-[0-9]+)?$')
ARCHIVER = re.compile(r'^(.*-)?ar(-[0-9]+)?$')
SKIP_NEXT = {'-o', '-MF', '-MT', '-MQ'}
JOIN_NEXT = {'-I', '-isystem', '-iquote', '-idirafter', '-include', '-Xclang', '-D', '-U', '-x'}
RUNTIME_SONAME = re.compile(r'^lib(stdc\+\+|gcc_s|gomp|omp|iomp5|c\+\+|c\+\+abi)\.so')
OPT_FLAG = re.compile(r'^-O([0-3sgz]|fast)?$')
DEBUG_FLAG = re.compile(r'^-g(gdb|dwarf)?(-?[0-9])?$')
DEBUG_CHECKED = re.compile(r'^(zendnnl/lib/libzendnnl(_archive)?\.(a|so(\.[0-9]+)*)|gtests/gtests)$')


def run(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, errors='replace', env=env).stdout


def print_file_name(cxx, lib):
    """The compiler's own copy of lib, resolved, or None."""
    if not cxx or not os.access(cxx, os.X_OK):
        return None
    p = run([cxx, '-print-file-name=' + lib]).strip()
    return os.path.realpath(p) if os.path.isabs(p) and os.path.exists(p) else None


def own_copy(cxx, so):
    """The file the compiler links for soname so: its unversioned lib*.so,
    resolved, unless that is a linker script (libgcc_s.so), then so itself.
    Asking for the soname alone can find another copy on the library path
    first (Ubuntu's clang-14 finds /lib's libomp.so.5 of any LLVM)."""
    p = print_file_name(cxx, re.sub(r'\.so\..*$', '.so', so))
    if p:
        with open(p, 'rb') as f:
            if f.read(4) == b'\x7fELF':
                return p
    return print_file_name(cxx, so)


def compiler_paths(cc, cxx, ver):
    """Masks for the compiler driver paths and its quoted full version (as
    generated headers record it), and the compiler's runtime folders."""
    drivers, rtdirs = [], set()
    for path, token in ((cxx, '<CXX>'), (cc, '<CC>')):
        if path and os.path.isabs(path):
            drivers += [(p, token) for p in {path, os.path.realpath(path)}]
    if ver:
        drivers.append(('"%s"' % ver, '"<CCVER>"'))
    if cxx and os.access(cxx, os.X_OK):
        for lib in RUNTIME_LIBS:
            p = run([cxx, '-print-file-name=' + lib]).strip()
            if os.path.isabs(p) and os.path.exists(p):
                d = os.path.dirname(p)
                rtdirs |= {d, os.path.normpath(d), os.path.realpath(d)}
    return drivers, rtdirs


def in_rtdirs(d, rtdirs):
    return d in rtdirs or os.path.normpath(d) in rtdirs or os.path.realpath(d) in rtdirs


def cache_paths(value, rtdirs, own, drivers):
    """Each path in a ;-list: in a runtime folder as <RTDIR>/<name>, else, if
    outside the build and source trees, resolved (/lib vs /usr/lib). The
    compiler paths stay as given, since the C and C++ drivers can resolve to
    one binary and must still mask as <CC> and <CXX>."""
    out = []
    for p in value.split(';'):
        if os.path.isabs(p):
            if in_rtdirs(os.path.dirname(p), rtdirs):
                p = '<RTDIR>/' + os.path.basename(p)
            elif p not in drivers and not p.startswith(own) and os.path.exists(p):
                p = os.path.realpath(p)
        out.append(p)
    return ';'.join(out)


def masker(bdir, src, drivers):
    subs = [(re.compile(re.escape(p) + r'(?![\w.+-])'), tok)
            for p, tok in sorted(drivers, key=lambda x: -len(x[0]))]
    subs += [(re.compile(re.escape(bdir)), '<BDIR>'), (re.compile(re.escape(src)), '<SRC>')]
    subs += [(re.compile(rx), rep) for rx, rep in FAMILY_MASKS]
    def norm(s):
        for rx, rep in subs:
            s = rx.sub(rep, s)
        return s.replace('\t', ' ').replace('\n', ' ')
    return norm


def compile_tokens(toks, src_file):
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in SKIP_NEXT:
            i += 2
            continue
        if t in JOIN_NEXT and i + 1 < len(toks):
            out.append(t + ' ' + toks[i + 1])
            i += 2
            continue
        if not (t in ('-c', '-MD', '-MMD') or t == src_file or t.endswith(('.o', '.obj'))
                or t.lower().endswith(SOURCE_EXT)):
            out.append(t)
        i += 1
    return out


def link_tokens(toks):
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == '-o':
            i += 2
            continue
        if t.startswith('-'):
            out.append(t)
        elif re.search(r'\.(so(\.[0-9]+)*|a)$', t):
            out.append(os.path.basename(t))
        i += 1
    return out


def build_type_flags(toks):
    """Optimization level, debug info and NDEBUG of one compile command: the
    last flag of each kind wins, and no -O means -O0."""
    opt, dbg, ndebug, prev = '-O0', 'no', 'no', ''
    for t in toks:
        if OPT_FLAG.match(t):
            opt = '-O1' if t == '-O' else t
        elif DEBUG_FLAG.match(t):
            dbg = 'no' if t.endswith('0') else 'yes'
        elif re.match(r'^-DNDEBUG(=|$)', t) or (prev == '-D' and re.match(r'^NDEBUG(=|$)', t)):
            ndebug = 'yes'
        elif t == '-UNDEBUG' or (prev == '-U' and t == 'NDEBUG'):
            ndebug = 'no'
        prev = t
    return opt, dbg, ndebug


def compdb(d):
    out = run([NINJA, '-C', d, '-t', 'compdb'])
    try:
        return json.loads(out or '[]')
    except ValueError:
        return []


def sha256(path, norm):
    with open(path, 'rb') as f:
        data = f.read()
    return hashlib.sha256(norm(data.decode('utf-8', 'replace')).encode()).hexdigest()


def is_elf(path):
    try:
        with open(path, 'rb') as f:
            return f.read(4) == b'\x7fELF'
    except OSError:
        return False


def collect(bdir, src, fdir, build_log, cc, cxx, ver):
    drivers, rtdirs = compiler_paths(cc, cxx, ver)
    norm = masker(bdir, src, drivers)
    facts = set()

    for scope, path in (('top', os.path.join(bdir, 'CMakeCache.txt')),
                        ('zendnnl', os.path.join(bdir, 'zendnnl', 'CMakeCache.txt'))):
        try:
            lines = open(path, errors='replace').read().splitlines()
        except OSError:
            continue
        for ln in lines:
            m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*):([A-Z]+)=(.*)$', ln)
            if m and m.group(2) not in ('INTERNAL', 'STATIC') and CACHE_KEY.match(m.group(1)):
                facts.add(('cache', '%s %s:%s' % (scope, m.group(1), m.group(2)),
                           norm(cache_paths(m.group(3), rtdirs, (bdir, src), (cc, cxx)))))

    # Build type facts: cache rows (project, variable, value), compile rows
    # (project, language, -O, -g, NDEBUG) with a count and an example file,
    # and debuginfo rows (installed file, yes/no).
    bt_cache, bt_compile, bt_example, bt_debug = [], {}, {}, []
    for d, dirs, files in os.walk(bdir):
        dirs[:] = [x for x in dirs if x not in ('install', 'CMakeFiles', '.git')]
        if 'build.ninja' not in files:
            continue
        rel = os.path.relpath(d, bdir)
        proj = 'top' if rel == '.' else rel
        if 'CMakeCache.txt' in files:
            for ln in open(os.path.join(d, 'CMakeCache.txt'), errors='replace'):
                m = re.match(r'^(CMAKE_BUILD_TYPE|ZENDNNL_BUILD_TYPE):[A-Z]+=(.*)$', ln.rstrip('\r\n'))
                if m:
                    bt_cache.append((proj, m.group(1), m.group(2)))
        for e in compdb(d):
            cmd = e.get('command') or ' '.join(shlex.quote(a) for a in e.get('arguments', []))
            for seg in cmd.split('&&'):
                try:
                    toks = shlex.split(seg)
                except ValueError:
                    continue
                tool = os.path.basename(toks[0]) if toks else ''
                is_ar = bool(ARCHIVER.match(tool))
                if not (DRIVER.match(tool) or is_ar):
                    continue
                if '-c' in toks:
                    f = e.get('file', '')
                    lang = 'C' if f.endswith('.c') else 'ASM' if f.lower().endswith(('.s', '.asm')) else 'CXX'
                    for t in compile_tokens(toks[1:], f):
                        facts.add(('flags', '%s %s %s' % (proj, lang, norm(t)), '1'))
                    key = (proj, lang) + build_type_flags(toks[1:])
                    bt_compile[key] = bt_compile.get(key, 0) + 1
                    bt_example.setdefault(key, norm(f))
                elif '-o' in toks or is_ar:
                    for t in link_tokens(toks[1:]):
                        facts.add(('flags', '%s LINK %s' % (proj, norm(t)), '1'))

    inst = os.path.join(bdir, 'install')
    files, needed, runpath = [], [], []
    for d, dirs, fs in os.walk(inst):
        for x in fs:
            p = os.path.join(d, x)
            rel = os.path.relpath(p, inst)
            files.append(rel)
            if os.path.islink(p):
                v = '-> ' + norm(os.readlink(p))
            elif x.endswith(HEADER_EXT):
                v = sha256(p, norm)
            else:
                v = '-'
            facts.add(('install', 'file ' + norm(rel), v))
            if not os.path.islink(p) and DEBUG_CHECKED.match(rel):
                has = '.debug_info' in run(['readelf', '-S', '-W', p])
                bt_debug.append((rel, 'yes' if has else 'no'))
            if os.path.islink(p) or not is_elf(p):
                continue
            dyn = run(['readelf', '-d', p])
            for so in re.findall(r'\(NEEDED\)\s+Shared library: \[(.+?)\]', dyn):
                needed.append((rel, so))
                facts.add(('needed', '%s %s' % (norm(rel), so), '1'))
            for rp in re.findall(r'\((?:RUNPATH|RPATH)\)\s+Library r(?:un)?path: \[(.+?)\]', dyn):
                runpath.append((rel, rp))
                kept = [e for e in rp.split(':') if not (os.path.isabs(e) and in_rtdirs(e, rtdirs))]
                if kept:
                    facts.add(('needed', '%s RUNPATH' % norm(rel), norm(':'.join(kept))))
            if re.search(r'(^|/)libzendnnl\.so', rel):
                for ln in run(['nm', '-D', '--defined-only', '-C', p]).splitlines():
                    parts = ln.split(' ', 2)
                    if len(parts) < 3 or parts[1] not in ('T', 'D', 'B', 'R'):
                        continue
                    name = parts[2]
                    head = name.split('(')[0]
                    if (head.startswith('zendnnl::') and '<' not in head) or \
                            ('::' not in name and 'zendnn' in name.lower()):
                        facts.add(('exports', name, '1'))

    # Where the installed gtests finds its C++ and OpenMP runtimes through its
    # RUNPATH alone, against the compiler's own copy of each.
    runtime = []
    gtests = os.path.join(inst, 'gtests', 'gtests')
    if os.path.isfile(gtests):
        env = {k: v for k, v in os.environ.items() if k != 'LD_LIBRARY_PATH'}
        for so, path in re.findall(r'^\s*(\S+) => (not found|\S+)', run(['ldd', gtests], env), re.M):
            if RUNTIME_SONAME.match(so):
                got = 'not found' if path == 'not found' else os.path.realpath(path)
                runtime.append(('gtests/gtests', so, got, own_copy(cxx, so) or '?'))

    warnings = set()
    if build_log and os.path.isfile(build_log):
        rx = re.compile(r'^(\S+?):[0-9]+(?::[0-9]+)?: warning: (.*)$')
        for ln in open(build_log, errors='replace'):
            m = rx.match(ln.rstrip('\r\n'))
            if m:
                warnings.add(norm('%s: %s' % (os.path.basename(m.group(1)), m.group(2))))

    os.makedirs(fdir, exist_ok=True)
    with open(os.path.join(fdir, 'facts.tsv'), 'w') as f:
        for c, k, v in sorted(facts):
            f.write('%s\t%s\t%s\n' % (c, k, v))
    with open(os.path.join(fdir, 'files.txt'), 'w') as f:
        f.writelines(r + '\n' for r in sorted(files))
    with open(os.path.join(fdir, 'needed.tsv'), 'w') as f:
        f.writelines('%s\t%s\n' % r for r in sorted(needed))
    with open(os.path.join(fdir, 'runpath.tsv'), 'w') as f:
        f.writelines('%s\t%s\n' % r for r in sorted(runpath))
    with open(os.path.join(fdir, 'runtime.tsv'), 'w') as f:
        f.writelines('%s\t%s\t%s\t%s\n' % r for r in sorted(runtime))
    with open(os.path.join(fdir, 'warnings.txt'), 'w') as f:
        f.writelines(w + '\n' for w in sorted(warnings))
    with open(os.path.join(fdir, 'buildtype.tsv'), 'w') as f:
        f.writelines('cache\t%s\t%s\t%s\n' % r for r in sorted(bt_cache))
        f.writelines('compile\t%s\t%s\t%s\t%s\t%s\t%d\t%s\n' % (k + (n, bt_example[k]))
                     for k, n in sorted(bt_compile.items()))
        f.writelines('debuginfo\t%s\t%s\n' % r for r in sorted(bt_debug))


def load(path):
    facts = {}
    for ln in open(path):
        c, k, v = ln.rstrip('\n').split('\t', 2)
        facts[c + ' ' + k] = v
    return facts


def diff(fa, fb, expected_re, out_tsv, unexpected_tsv, expected_tsv):
    a, b = load(fa), load(fb)
    pats = [re.compile(p) for p in open(expected_re).read().splitlines() if p]
    rows = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if va == vb:
            continue
        kind = 'only_in_b' if va is None else 'only_in_a' if vb is None else 'changed'
        cls = 'expected' if any(p.search(k) for p in pats) else 'unexpected'
        rows.append((k, kind, va or '', vb or '', cls))
    with open(out_tsv, 'w') as f:
        f.write('item\tkind\ta\tb\tclass\n')
        f.writelines('\t'.join(r) + '\n' for r in rows)
    for path, cls in ((unexpected_tsv, 'unexpected'), (expected_tsv, 'expected')):
        with open(path, 'w') as f:
            f.writelines('\t'.join(r[:4]) + '\n' for r in rows if r[4] == cls)


if __name__ == '__main__':
    NINJA = os.environ.get('NINJA', 'ninja')
    if sys.argv[1] == 'collect':
        collect(*sys.argv[2:9])
    else:
        diff(*sys.argv[2:8])
PYEOF
}

# collect <build dir> <label> <facts dir>: info.txt, then the python facts.
collect() {
  local bdir="$1" fdir="$3" info log commit cc cxx
  mkdir -p "${fdir}"
  info="${bdir}/sweep_build_info.txt"
  commit="" log="" cc="" cxx=""
  if [ -f "${info}" ]; then
    commit="$(commit_state "${info}")"
    cc="$(sed -n 's/^cc=//p' "${info}")"
    cxx="$(sed -n 's/^cxx=//p' "${info}")"
    log="$(sed -n 's/^build_log=//p' "${info}")"
  fi
  [ -n "${log}" ] && [ -f "${log}" ] || log="$(find_build_log "$(basename "${bdir}")")"
  if [ -z "${commit}" ] && [ -n "${log}" ]; then
    commit="$(commit_state "${log%_build.log}_env.log")"
  fi
  {
    echo "dir=${bdir}"
    echo "commit=${commit:-unknown}"
    echo "build_log=${log:-none}"
    echo "clang=$(sed -n 's/^clang=//p' "${info}" 2>/dev/null)"
    echo "cxx=${cxx:-unknown}"
  } > "${fdir}/info.txt"
  NINJA="${NINJA}" python3 "${HELPER}" collect "${bdir}" "${ZENDNN_DIR}" "${fdir}" "${log}" "${cc}" "${cxx}" \
    "$(sed -n 's/^clang=//p' "${fdir}/info.txt")"
}

# compare <group> <expected list> <label a> <label b>
compare() {
  local group="$1" a="$3" b="$4" tmp="${OUT_DIR}/tmp" nu ne ca cb status detail
  local -n expected="EXPECTED_$2"
  printf '%s\n' "${expected[@]+"${expected[@]}"}" > "${tmp}/expected_re.txt"
  python3 "${HELPER}" diff "${OUT_DIR}/facts/${a}/facts.tsv" "${OUT_DIR}/facts/${b}/facts.tsv" \
    "${tmp}/expected_re.txt" "${OUT_DIR}/diffs/${group}_${a}_vs_${b}.tsv" \
    "${tmp}/unexpected.tsv" "${tmp}/expected.tsv"
  nu="$(wc -l < "${tmp}/unexpected.tsv")"; ne="$(wc -l < "${tmp}/expected.tsv")"
  ca="$(commit_of "${a}")"; cb="$(commit_of "${b}")"
  if ! same_source "${ca}" "${cb}"; then
    status=SOURCE_DIFFERS; detail="built from $(short_commit "${ca}") and $(short_commit "${cb}")"; STATUS_SRC=1
  elif [ "${nu}" -gt 0 ]; then
    status=FAIL; detail="${nu} unexpected differences"; STATUS_FAIL=1
  else
    status=PASS; detail=""
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${group}" "${a}" "${b}" "${status}" "${nu}" "${ne}" "${detail}" >> "${SUMMARY}"
  {
    echo "[${status}] ${group}: ${a} vs ${b}${detail:+  (${detail})}"
    echo "    unexpected differences: ${nu}"
    list_items "${tmp}/unexpected.tsv" "${MAX_ITEMS}"
    echo "    expected differences: ${ne} ($(cut -f1 "${tmp}/expected.tsv" | cut -d' ' -f1 | sort | uniq -c \
                                           | awk '{ printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2 }'))"
    echo "    all differences: ${OUT_DIR}/diffs/${group}_${a}_vs_${b}.tsv"
    echo
  } >> "${REPORT}"
  printf '  %-14s %-26s %-26s %s\n' "${status}" "${a}" "${b}" "${detail}"
}

# compare_warnings <label a> <label b>
compare_warnings() {
  local a="$1" b="$2" fa="${OUT_DIR}/facts/$1" fb="${OUT_DIR}/facts/$2" tmp="${OUT_DIR}/tmp"
  local na nb nnew ngone status detail
  LC_ALL=C comm -13 "${fa}/warnings.txt" "${fb}/warnings.txt" > "${tmp}/new.txt"
  LC_ALL=C comm -23 "${fa}/warnings.txt" "${fb}/warnings.txt" > "${tmp}/gone.txt"
  na="$(wc -l < "${fa}/warnings.txt")"; nb="$(wc -l < "${fb}/warnings.txt")"
  nnew="$(wc -l < "${tmp}/new.txt")"; ngone="$(wc -l < "${tmp}/gone.txt")"
  if grep -qx 'build_log=none' "${fa}/info.txt" "${fb}/info.txt"; then
    status=NOLOG; detail="no build log found for one of the builds"
  elif ! same_source "$(commit_of "${a}")" "$(commit_of "${b}")"; then
    status=SOURCE_DIFFERS; detail="${na} vs ${nb} warnings"; STATUS_SRC=1
  elif [ "${nnew}" -gt 0 ]; then
    status=WARN; detail="${na} -> ${nb} warnings, ${nnew} new, ${ngone} gone"
  else
    status=PASS; detail="${na} -> ${nb} warnings, ${ngone} gone"
  fi
  printf 'warnings\t%s\t%s\t%s\t%s\t%s\t%s\n' "${a}" "${b}" "${status}" "${nnew}" "${ngone}" "${detail}" >> "${SUMMARY}"
  {
    echo "[${status}] warnings: ${a} vs ${b}  (${detail})"
    echo "    new warnings by flag:"
    grep -oE '\[-W[^]]+\]$' "${tmp}/new.txt" | sort | uniq -c | sort -rn \
      | awk '{ printf "      %s x%s\n", $2, $1 }'
    if [ "${MAX_ITEMS}" -eq 0 ]; then
      echo "    new warnings:"
      sed 's/^/      /' "${tmp}/new.txt"
    else
      echo "    new warnings (first ${MAX_ITEMS}):"
      head -n "${MAX_ITEMS}" "${tmp}/new.txt" | sed 's/^/      /'
    fi
    echo "    gone by flag:"
    grep -oE '\[-W[^]]+\]$' "${tmp}/gone.txt" | sort | uniq -c | sort -rn \
      | awk '{ printf "      %s x%s\n", $2, $1 }'
    echo
  } >> "${REPORT}"
  printf '  %-14s %-26s %-26s %s\n' "${status}" "${a}" "${b}" "${detail}"
}

# check_build_type <label> <build type>
check_build_type() {
  local label="$1" btype="$2" fdir="${OUT_DIR}/facts/$1" problems=()
  local bt="${OUT_DIR}/facts/$1/buildtype.tsv" name opt dbg nd p v bad rel has cfg
  case "${btype}" in
    release)        name=Release;        opt=-O3; dbg=no;  nd=yes ;;
    relwithdebinfo) name=RelWithDebInfo; opt=-O2; dbg=yes; nd=yes ;;
    debug)          name=Debug;          opt=-O0; dbg=yes; nd=no ;;
    minsizerel)     name=MinSizeRel;     opt=-Os; dbg=no;  nd=yes ;;
    relwithassert)  name=RelWithAssert;  opt=-O3; dbg=no;  nd=no ;;
  esac
  cache_of() {
    awk -F'\t' -v p="$1" -v k="$2" '$1 == "cache" && $2 == p && $3 == k { v = $4; f = 1 }
                                    END { print f ? v : "<none>" }' "${bt}"
  }
  v="$(cache_of top ZENDNNL_BUILD_TYPE)"
  [ "${v}" = "${name}" ] || problems+=("ZENDNNL_BUILD_TYPE is '${v}', expected ${name}")
  for p in "${TYPED_PROJECTS[@]}" "${RELEASE_PROJECTS[@]}"; do
    v="$(cache_of "${p}" CMAKE_BUILD_TYPE)"
    [ "${v}" = "<none>" ] && [ "${p}" != zendnnl ] && continue
    if [[ " ${TYPED_PROJECTS[*]} " == *" ${p} "* ]]; then
      [ "${v}" = "${name}" ] || problems+=("${p} CMAKE_BUILD_TYPE is '${v}', expected ${name}")
    else
      [ "${v}" = Release ] || problems+=("${p} CMAKE_BUILD_TYPE is '${v}', expected Release in every build type")
    fi
  done
  bad="$(awk -F'\t' -v o="${opt}" -v g="${dbg}" -v n="${nd}" -v projs=" ${TYPED_PROJECTS[*]} " '
           $1 == "compile" && index(projs, " " $2 " ") && !($4 == o && $5 == g && $6 == n) {
             printf "%s%s %s: %d with %s%s%s (e.g. %s)", (k++ ? ", " : ""), $2, $3, $7, $4,
                    ($5 == "yes" ? " -g" : ""), ($6 == "yes" ? " -DNDEBUG" : ""), $8 }' "${bt}")"
  [ -n "${bad}" ] && problems+=("compile commands without the ${name} flags: ${bad}")
  grep -q $'^compile\tzendnnl\t' "${bt}" \
    || problems+=("no zendnnl compile commands found in <build>/zendnnl/build.ninja")
  grep -q $'^debuginfo\tgtests/gtests\t' "${bt}" || problems+=("gtests/gtests not checked for debug info")
  while IFS=$'\t' read -r _ rel has; do
    case "${btype}:${has}" in
      release:yes|minsizerel:yes|relwithassert:yes) problems+=("${rel} has debug info (.debug_info)") ;;
      debug:no|relwithdebinfo:no) problems+=("${rel} has no debug info (.debug_info)") ;;
    esac
  done < <(grep $'^debuginfo\t' "${bt}")
  cfg="$(grep -E '^zendnnl/lib/cmake/zendnnl_targets-[a-z]+\.cmake$' "${fdir}/files.txt" | paste -sd' ' -)"
  [ "${cfg}" = "zendnnl/lib/cmake/zendnnl_targets-${btype}.cmake" ] \
    || problems+=("installed zendnnl CMake config is '${cfg:-none}', expected zendnnl_targets-${btype}.cmake")
  local status=PASS detail
  [ "${#problems[@]}" -eq 0 ] || { status=FAIL; STATUS_FAIL=1; }
  detail="$(printf '%s; ' "${problems[@]+"${problems[@]}"}")"
  detail="${detail%; }"
  printf 'buildtype\t%s\t-\t%s\t%s\t0\t%s\n' "${label}" "${status}" "${#problems[@]}" "${detail}" >> "${SUMMARY}"
  {
    echo "[${status}] buildtype: ${label} (${name}: ${opt}$([ "${dbg}" = yes ] && echo ' -g')$([ "${nd}" = yes ] && echo ' -DNDEBUG'))"
    echo "    build types: $(awk -F'\t' '$1 == "cache" && $4 != "" { printf "%s%s %s=%s", (k++ ? ", " : ""), $2, $3, $4 }' "${bt}")"
    awk -F'\t' '$1 == "compile" { printf "    compiled %s %s: %d with %s%s%s\n", $2, $3, $7, $4,
                                    ($5 == "yes" ? " -g" : ""), ($6 == "yes" ? " -DNDEBUG" : "") }' "${bt}"
    echo "    debug info: $(awk -F'\t' '$1 == "debuginfo" { printf "%s%s=%s", (k++ ? " " : ""), $2, $3 }' "${bt}")"
    [ "${#problems[@]}" -eq 0 ] || printf '    %s\n' "${problems[@]}"
    echo
  } >> "${REPORT}"
  printf '  %-14s %-26s %s\n' "${status}" "${label}" "${detail}"
}

# check_single <label> <link>
check_single() {
  local label="$1" link="$2" fdir="${OUT_DIR}/facts/$1" problems=() notes=()
  local f bad rp
  bad="$(awk -F'\t' '$2 ~ /^lib(gomp|iomp5|c\+\+|c\+\+abi)\.so/ { print $1 "=" $2 }' "${fdir}/needed.tsv" \
         | sort -u | paste -sd, -)"
  [ -n "${bad}" ] && problems+=("GNU OpenMP, Intel OpenMP or libc++ loaded: ${bad}")
  grep -q $'\tlibomp\.so' "${fdir}/needed.tsv" || problems+=("no installed binary loads libomp")
  for f in gtests/gtests $( [ "${link}" = shared ] && echo zendnnl/lib/libzendnnl.so \
                                                   || echo zendnnl/lib/libzendnnl_archive.a ); do
    grep -qxF "${f}" "${fdir}/files.txt" || problems+=("not installed: ${f}")
  done
  if [ "${link}" = shared ]; then
    grep -qE $'^gtests/gtests\tlibzendnnl\\.so' "${fdir}/needed.tsv" \
      || problems+=("gtests does not load libzendnnl.so")
    rp="$(awk -F'\t' '$1 == "gtests/gtests" { print $2 }' "${fdir}/runpath.tsv")"
    [[ ":${rp}:" == *':$ORIGIN/../zendnnl/lib:'* ]] \
      || problems+=("gtests RUNPATH is '${rp}', expected \$ORIGIN/../zendnnl/lib")
  elif grep -qE $'^gtests/gtests\tlibzendnnl\\.so' "${fdir}/needed.tsv"; then
    problems+=("static build's gtests loads libzendnnl.so")
  fi
  local bin so got want
  while IFS=$'\t' read -r bin so got want; do
    if [ "${got}" = "not found" ]; then
      problems+=("${bin} cannot find ${so}")
    elif [ "${want}" = "?" ]; then
      notes+=("${bin} loads ${so} from ${got}; the compiler reports no copy of its own to check against")
    elif [ "${got}" != "${want}" ]; then
      problems+=("${bin} loads ${so} from ${got}, not the compiler's ${want}")
    fi
  done < "${fdir}/runtime.tsv"
  local status=PASS detail=""
  if [ "${#problems[@]}" -gt 0 ]; then
    status=FAIL; STATUS_FAIL=1
  elif [ "${#notes[@]}" -gt 0 ]; then
    status=WARN
  fi
  detail="$(printf '%s; ' "${problems[@]+"${problems[@]}"}" "${notes[@]+"${notes[@]}"}")"
  detail="${detail%; }"; detail="${detail#; }"
  printf 'single\t%s\t-\t%s\t%s\t%s\t%s\n' "${label}" "${status}" "${#problems[@]}" "${#notes[@]}" "${detail}" >> "${SUMMARY}"
  {
    echo "[${status}] single: ${label}"
    echo "    runtime libraries: $(cut -f2 "${fdir}/needed.tsv" | grep -E '^lib(gomp|omp|iomp5|stdc\+\+|c\+\+|gcc_s)\.so' \
                                 | sort -u | paste -sd' ' -)"
    awk -F'\t' '{ printf "    gtests loads %s from %s\n", $2, $3 }' "${fdir}/runtime.tsv"
    echo "    gtests RUNPATH: $(awk -F'\t' '$1 == "gtests/gtests" { print $2 }' "${fdir}/runpath.tsv")"
    [ $(( ${#problems[@]} + ${#notes[@]} )) -eq 0 ] \
      || printf '    %s\n' "${problems[@]+"${problems[@]}"}" "${notes[@]+"${notes[@]}"}"
    echo
  } >> "${REPORT}"
  printf '  %-14s %-26s %s\n' "${status}" "${label}" "${detail}"
}

# --------------------------------------------------------------------------
# main

cd "${ZENDNN_DIR}" || exit 1
declare -A DIR_OF=() SKIPPED_WHY=()
for d in build-clang-*; do
  [[ "${d}" =~ ^build-clang-(static|shared)-(release|debug|relwithdebinfo|minsizerel|relwithassert)-([0-9]+)$ ]] || continue
  k="${BASH_REMATCH[3]} ${BASH_REMATCH[2]} ${BASH_REMATCH[1]}"
  [ -z "${COMPILERS}" ] || [[ " ${COMPILERS} " == *" ${k%% *} "* ]] || continue
  if [ ! -f "${d}/zendnnl/CMakeCache.txt" ]; then
    SKIPPED_WHY["${d}"]="zendnnl was never configured (a dependency failed to build, or the build stopped earlier); not compared"
  elif [ ! -f "${d}/install/gtests/gtests" ]; then
    SKIPPED_WHY["${d}"]="no install/gtests/gtests (the build failed or did not finish); not compared"
  else
    DIR_OF["${k}"]="${d}"
  fi
done
if [ "${#DIR_OF[@]}" -eq 0 ]; then
  echo "error: no complete build-clang-* builds found under ${ZENDNN_DIR}${COMPILERS:+ for Clang${COMPILERS}}" >&2
  for d in $(printf '%s\n' "${!SKIPPED_WHY[@]}" | sort); do echo "  ${d}: ${SKIPPED_WHY[${d}]}" >&2; done
  exit 1
fi
mapfile -t KEYS < <(printf '%s\n' "${!DIR_OF[@]}" | sort -k1,1n -k2,2 -k3,3)
mapfile -t VERSIONS < <(printf '%s\n' "${KEYS[@]}" | cut -d' ' -f1 | sort -un)
if [ -n "${REFERENCE}" ] && [[ " ${VERSIONS[*]} " != *" ${REFERENCE} "* ]]; then
  echo "error: no complete builds for reference clang-${REFERENCE} (found: ${VERSIONS[*]})" >&2
  exit 1
fi
REFERENCE="${REFERENCE:-${VERSIONS[0]}}"
label_of() { echo "clang${1}_${3}_${2}"; }
have() { [ -n "${DIR_OF["$1 $2 $3"]:-}" ]; }

mkdir -p "${OUT_DIR}/tmp" "${OUT_DIR}/diffs" || exit 1
HELPER="${OUT_DIR}/tmp/sweep_facts.py"
write_helper "${HELPER}"
printf 'group\ta\tb\tstatus\tunexpected\texpected\tdetail\n' > "${SUMMARY}"
{
  echo "ZenDNN Clang compiler sweep: build comparison"
  echo "started=$(ts) reference=clang-${REFERENCE} dir=${ZENDNN_DIR}"
  echo
} > "${REPORT}"
echo "output: ${OUT_DIR}"
for d in $(printf '%s\n' "${!SKIPPED_WHY[@]}" | sort); do
  detail="${SKIPPED_WHY[${d}]}"
  printf 'single\t%s\t-\tSKIPPED\t0\t0\t%s\n' "${d}" "${detail}" >> "${SUMMARY}"
  echo "[SKIPPED] ${d}: ${detail}" | tee -a "${REPORT}"
done

echo "[$(ts)] collecting ${#KEYS[@]} builds"
for k in "${KEYS[@]}"; do
  read -r ver btype link <<< "${k}"
  label="$(label_of "${ver}" "${btype}" "${link}")"
  collect "${ZENDNN_DIR}/${DIR_OF[${k}]}" "${label}" "${OUT_DIR}/facts/${label}"
  printf '  %-26s %-34s commit=%s\n' "${label}" "${DIR_OF[${k}]}" "$(commit_of "${label}" | cut -c1-10)"
  echo "build ${label}: $(tr '\n' ' ' < "${OUT_DIR}/facts/${label}/info.txt")" >> "${REPORT}"
done
echo >> "${REPORT}"

echo "[$(ts)] buildtype: build type settings, flags and debug info of each build"
for k in "${KEYS[@]}"; do
  read -r ver btype link <<< "${k}"
  check_build_type "$(label_of "${ver}" "${btype}" "${link}")" "${btype}"
done

echo "[$(ts)] single-build checks"
for k in "${KEYS[@]}"; do
  read -r ver btype link <<< "${k}"
  check_single "$(label_of "${ver}" "${btype}" "${link}")" "${link}"
done

echo "[$(ts)] link: static vs shared"
for ver in "${VERSIONS[@]}"; do
  for btype in "${BUILD_TYPES[@]}"; do
    have "${ver}" "${btype}" static && have "${ver}" "${btype}" shared || continue
    compare link link "$(label_of "${ver}" "${btype}" static)" "$(label_of "${ver}" "${btype}" shared)"
  done
done

echo "[$(ts)] type: Debug, RelWithDebInfo, MinSizeRel and RelWithAssert vs Release"
for ver in "${VERSIONS[@]}"; do
  for link in static shared; do
    have "${ver}" release "${link}" || continue
    for btype in debug relwithdebinfo minsizerel relwithassert; do
      have "${ver}" "${btype}" "${link}" || continue
      compare type type "$(label_of "${ver}" release "${link}")" "$(label_of "${ver}" "${btype}" "${link}")"
    done
  done
done

echo "[$(ts)] compiler: vs clang-${REFERENCE}"
for btype in "${BUILD_TYPES[@]}"; do
  for link in static shared; do
    have "${REFERENCE}" "${btype}" "${link}" || continue
    for ver in "${VERSIONS[@]}"; do
      [ "${ver}" != "${REFERENCE}" ] && have "${ver}" "${btype}" "${link}" || continue
      compare compiler compiler "$(label_of "${REFERENCE}" "${btype}" "${link}")" "$(label_of "${ver}" "${btype}" "${link}")"
    done
  done
done

echo "[$(ts)] warnings: vs clang-${REFERENCE}"
for btype in "${BUILD_TYPES[@]}"; do
  for link in static shared; do
    have "${REFERENCE}" "${btype}" "${link}" || continue
    for ver in "${VERSIONS[@]}"; do
      [ "${ver}" != "${REFERENCE}" ] && have "${ver}" "${btype}" "${link}" || continue
      compare_warnings "$(label_of "${REFERENCE}" "${btype}" "${link}")" "$(label_of "${ver}" "${btype}" "${link}")"
    done
  done
done
rm -rf "${OUT_DIR}/tmp"

echo
awk -F'\t' 'NR > 1 { n[$1 " " $4]++; g[$1] = 1; s[$4] = 1 }
  END { for (x in g) { printf "  %-9s", x; for (y in s) if (n[x " " y]) printf " %s=%d", y, n[x " " y]; printf "\n" } }' \
  "${SUMMARY}" | sort | tee -a "${REPORT}"
echo "report: ${REPORT}"
if [ "${STATUS_FAIL}" -ne 0 ]; then exit 1; fi
if [ "${STATUS_SRC}" -ne 0 ]; then exit 2; fi
exit 0
