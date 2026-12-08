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
# Compare the builds made by run_msvc_compiler_sweep.sh with each other. Each
# comparison changes one thing only, so every difference has a single cause,
# and checks that the two builds differ only in the ways that change implies:
#
#     link      static vs shared, for each compiler and build type
#     type      Debug, RelWithDebInfo, MinSizeRel and RelWithAssert vs
#               Release, for each compiler and library type
#     compiler  each compiler vs the reference compiler, for each library type
#               and build type
#     warnings  build warnings of each compiler vs the reference compiler
#
# For each build it collects:
#
#     cache     the top-level and inner zendnnl CMake caches
#     flags     compile and link flags of every sub-project, from build.ninja
#     install   the install tree, with a hash of every header
#     exports   the API exported by zendnnl.dll (shared builds): named,
#               non-template zendnnl functions and variables, and extern "C"
#               symbols
#     dlls      the DLLs each installed binary loads
#     buildtype the CMAKE_BUILD_TYPE of every sub-project, the optimization,
#               inlining, run-time checks, debug info and NDEBUG of every
#               compile statement, and whether the installed gtests and
#               zendnnl library carry debug info
#
# Build directory, source directory, MSVC toolset paths and cl versions are
# masked first.
#
# Each build is checked to be the build type its folder names ("buildtype"):
#
#     - ZENDNNL_BUILD_TYPE, and the CMAKE_BUILD_TYPE of zendnnl, examples,
#       benchdnn and aoclutils, is the build type; aocldlp, onednn, gtest and
#       fbgemm are Release in every build type, and so is aoclutils in
#       MinSizeRel and RelWithAssert builds, which it does not accept
#     - every zendnnl, examples, benchdnn and aoclutils compile statement has
#       the build type's flags: Release /O2 /Ob2 and /DNDEBUG without /Zi,
#       RelWithDebInfo /O2 /Ob1, /Zi and /DNDEBUG, Debug /Od /Ob0 /RTC1 and
#       /Zi without /DNDEBUG, MinSizeRel /O1 /Ob1 and /DNDEBUG without /Zi,
#       RelWithAssert /O2 /Ob2 without /Zi and /DNDEBUG (the last flag of each
#       kind counts; /Z7 and /ZI count as /Zi); aoclutils has the Release
#       flags where it is Release
#     - the installed gtests.exe and zendnnl.dll have a CodeView (PDB) debug
#       directory, and zendnnl_archive.lib has .debug$T type records, in
#       Debug and RelWithDebInfo builds, and none in the other builds
#     - the installed zendnnl CMake config is zendnnl_targets-<type>.cmake
#
# Each build is also checked on its own ("single"): Debug must
# use only the debug C runtime and the other build types only the release one,
# in every compiled target that something links and in every installed binary,
# and the expected libraries and gtests binary must be installed. A target with
# another runtime whose library nothing links is reported as WARN; one compiled
# with more than one runtime fails.
#
# Two builds made from different source are reported as SOURCE_DIFFERS: their
# differences are listed but not judged, since source changes show up too.
# Commits that differ only in scripts/, docs/ or *.md count as the same source.
# Uncommitted changes there are ignored; two builds with other uncommitted
# changes count as the same source only if they are on the same commit with
# identical changes (source_diff, a hash run_msvc_compiler_sweep.sh records),
# and a build that recorded changes but no source_diff matches no other build.
#
# USAGE (Git Bash):
#
#     scripts/compiler_sweep/msvc/compare_msvc_compiler_sweep_builds.sh [-c|--compilers LIST]
#         [-r|--reference VER] [-o|--out DIR] [-n|--max-items N]
#
#     -c, --compilers LIST compilers whose builds to compare, comma or space
#                          separated, e.g. 1952 or 1950,1952 (default: all
#                          found); the reference compiler's builds are always
#                          included
#     -r, --reference VER  reference compiler, which must have builds
#                          (default: the oldest compiler found)
#     -o, --out DIR        report folder (default:
#                          <ZenDNN>/compiler_sweep_compare/<timestamp>)
#     -n, --max-items N    list at most N differences per comparison
#                          (default: all)
#
# Builds are the build-msvc-<link>-<type>-<ver> folders under <ZenDNN>. One
# whose inner zendnnl build was never configured (a dependency failed to
# build) or that installed no gtests (a failed build) is listed as SKIPPED and
# not compared. The commit and build log of each build are read from its
# sweep_build_info.txt, or else from the newest matching logs under
# <ZenDNN>/compiler_sweep_logs.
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
REFERENCE=""
COMPILERS=""
OUT_DIR=""
MAX_ITEMS=0
PROJECTS=(zendnnl onednn aocldlp aoclutils gtest examples benchdnn)
BUILD_TYPES=(release debug relwithdebinfo minsizerel relwithassert)

usage() {
  cat <<EOF
usage: $(basename "$0") [-c|--compilers LIST] [-r|--reference VER] [-o|--out DIR] [-n|--max-items N]

  -c, --compilers LIST compilers whose builds to compare, e.g. 1952 or 1950,1952
                       (default: all found); the reference's builds are always included
  -r, --reference VER  reference compiler (default: the oldest compiler found)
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
[ -z "${REFERENCE}" ] || [[ "${REFERENCE}" =~ ^19[0-9]{2}$ ]] \
  || { echo "error: bad reference compiler '${REFERENCE}' (expected e.g. 1943)" >&2; exit 1; }
for v in ${COMPILERS}; do
  [[ "${v}" =~ ^19[0-9]{2}$ ]] || { echo "error: bad compiler '${v}' (expected e.g. 1943)" >&2; exit 1; }
done
[[ "${MAX_ITEMS}" =~ ^[0-9]+$ ]] || { echo "error: bad --max-items '${MAX_ITEMS}' (expected a number)" >&2; exit 1; }
OUT_DIR="${OUT_DIR:-${ZENDNN_DIR}/compiler_sweep_compare/$(date +%Y%m%d_%H%M%S)}"
case "${OUT_DIR}" in /*|[A-Za-z]:*) ;; *) OUT_DIR="${PWD}/${OUT_DIR}" ;; esac
SUMMARY="${OUT_DIR}/summary.tsv"
REPORT="${OUT_DIR}/report.txt"

# --------------------------------------------------------------------------
# Expected differences, per comparison, as extended regular expressions
# matched against "<category> <key>". Anything else is unexpected.

# Static and shared binaries load different DLLs (code moves into zendnnl.dll);
# the C runtime they load is checked on each build instead.
EXPECTED_link=(
  '^cache (top|zendnnl) ZENDNNL_LIB_BUILD_(ARCHIVE|SHARED):'
  '^flags [a-z]+ DEFINES -D(ZENDNNL_DLL|ZENDNNL_DLL_EXPORTS|zendnnl_EXPORTS)$'
  '^flags zendnnl LINK_FLAGS /DEF:'
  '^flags [a-z]+ LINK_LIBRARIES '
  '^install file zendnnl/lib/zendnnl(_archive)?\.(lib|dll|pdb|exp)$'
  '^exports '
  '^dlls '
)
EXPECTED_type=(
  '^cache (top|zendnnl) (CMAKE_BUILD_TYPE|ZENDNNL_BUILD_TYPE):'
  '^flags [a-z]+ (FLAGS|LANGUAGE_COMPILE_FLAGS) ([-/](O[12dx]|Ob[0-3]|RTC1|Zi|Z7|M[DT]d?)|[-/]DNDEBUG)$'
  '^flags [a-z]+ LINK_FLAGS /(debug|INCREMENTAL(:NO)?)$'
  '^install file .*\.pdb$'
  '^install file .*targets-(release|debug|relwithdebinfo|minsizerel|relwithassert)\.cmake$'
  '^install file deps/aoclutils/include/au/config\.h$'
  '^dlls [^ ]+ ((msvcp140|vcruntime140|vcruntime140_1|ucrtbase|vcomp140|concrt140)d?\.dll|api-ms-win-crt-.*|advapi32\.dll)$'
)
EXPECTED_compiler=()

# Sub-projects the superbuild configures with ZENDNNL_BUILD_TYPE (on Windows
# aoclutils too), and those built as Release whatever it is
# (cmake/ExternProj*.cmake). In Debug builds the Release ones use the debug C
# runtime, which check_single checks. json gets no build type.
TYPED_PROJECTS=(zendnnl examples benchdnn aoclutils)
RELEASE_PROJECTS=(aocldlp onednn gtest fbgemm)
# Build types in which aoclutils, which rejects them, is configured as Release.
AOCLUTILS_RELEASE_TYPES=(minsizerel relwithassert)

# --------------------------------------------------------------------------
# helpers

ts() { date '+%Y-%m-%d %H:%M:%S'; }
re_escape() { printf '%s' "$1" | sed 's/[][\.*^$+?(){}|#]/\\&/g'; }

# sed script masking build dir $1, the source dir, toolset and Visual Studio
# paths (which may contain spaces, as under C:/Program Files), cl versions, the
# compiler version AOCL-DLP records in its config header, and the -dbg suffix
# AOCL-Utils gives its Debug libraries. A path component may contain single
# spaces, but not ':' or a following word starting with '-' or '/', so a mask
# does not run on into the next flag or path.
make_norm() {
  local bw bu rw ru
  bw="$(re_escape "$(cygpath -m "$1")")"; bu="$(re_escape "$1")"
  rw="$(re_escape "$(cygpath -m "${ZENDNN_DIR}")")"; ru="$(re_escape "${ZENDNN_DIR}")"
  printf 's#%s#<BDIR>#gI\n' "${bw}" "${bu}"
  printf 's#%s#<SRC>#gI\n' "${rw}" "${ru}"
  cat <<'EOF'
s#([A-Za-z]:|/[A-Za-z])(/[^;"/: ]+( [^;"/: -][^;"/: ]*)*)*/VC/Tools/MSVC/14\.[0-9]+\.[0-9]+#<TOOLSET>#gI
s#([A-Za-z]:|/[A-Za-z])(/[^;"/: ]+( [^;"/: -][^;"/: ]*)*)*/Microsoft Visual Studio/[0-9]+/[A-Za-z]+#<VSROOT>#gI
s#([A-Za-z]:|/[A-Za-z])/msvs[A-Za-z0-9]*#<VSROOT>#gI
s#\b19\.[0-9]{2}\.[0-9]{5}(\.[0-9]+)?\b#<CLVER>#g
s#(DLP_COMPILER_VERSION[[:space:]]+)"19[0-9]{2}"#\1"<MSCVER>"#
s#-dbg\.lib\b#.lib#g
EOF
}

# norm <sed script>: CRLF and backslashes removed, then masked.
norm() { tr -d '\r' | tr '\\' '/' | sed -E -f "$1"; }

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

# commit_state <sweep_build_info.txt or env log>: the commit, with
# +dirty:<source_diff> for uncommitted source changes, or +dirty if changes
# were recorded without a source_diff.
commit_state() {
  local c n d
  c="$(sed -n 's/^commit=//p' "$1" | tr -d '\r' | head -n1)"
  [ -n "${c}" ] || return 0
  n="$(sed -n 's/^tracked_changes=//p' "$1" | tr -d '\r ' | head -n1)"
  d="$(sed -n 's/^source_diff=//p' "$1" | tr -d '\r ' | head -n1)"
  case "${d}" in
    none) echo "${c}" ;;
    ?*) echo "${c}+dirty:${d}" ;;
    *) case "${n}" in ''|0) echo "${c}" ;; *) echo "${c}+dirty" ;; esac ;;
  esac
}

# short_commit <commit state>: the commit cut to 10 characters, with any
# +dirty suffix kept.
short_commit() {
  local c="${1%%+*}"
  if [ "${c}" = "$1" ]; then echo "${c:0:10}"; else echo "${c:0:10}+${1#*+}"; fi
}

# --------------------------------------------------------------------------
# fact collection for one build: writes <facts>/facts.tsv (category, key,
# value), dlls.tsv (binary, dll), runtimes.tsv (project, runtime flag),
# buildtype.tsv, warnings.txt and info.txt.

collect() {
  local bdir="$1" label="$2" fdir="$3" link="$4"
  local nsed="${fdir}/norm.sed" inst="${bdir}/install" proj f db info log commit rel has
  mkdir -p "${fdir}"
  make_norm "${bdir}" > "${nsed}"

  # commit and build log
  info="${bdir}/sweep_build_info.txt"
  commit="" log=""
  if [ -f "${info}" ]; then
    commit="$(commit_state "${info}")"
    log="$(sed -n 's/^build_log=//p' "${info}" | tr -d '\r')"
  fi
  [ -n "${log}" ] && [ -f "${log}" ] || log="$(find_build_log "$(basename "${bdir}")")"
  if [ -z "${commit}" ] && [ -n "${log}" ] && [ -f "${log%_build.log}_env.log" ]; then
    commit="$(commit_state "${log%_build.log}_env.log")"
  fi
  { echo "dir=${bdir}"; echo "commit=${commit:-unknown}"; echo "build_log=${log:-none}"; } > "${fdir}/info.txt"

  {
    # cache
    for f in "${bdir}/CMakeCache.txt:top" "${bdir}/zendnnl/CMakeCache.txt:zendnnl"; do
      [ -f "${f%:*}" ] || continue
      grep -vE '^(//|#|[[:space:]]*$)' "${f%:*}" | norm "${nsed}" \
        | awk -v p="${f##*:}" '{
            i = index($0, "="); k = substr($0, 1, i - 1); v = substr($0, i + 1)
            if (k ~ /:INTERNAL$/ && (v ~ /<BDIR>/ || k ~ /^CMAKE_/)) next
            # CMake default from the ProgramFiles variable; ZenDNN sets its own.
            if (p == "top" && k ~ /^CMAKE_INSTALL_PREFIX:/) next
            print "cache\t" p " " k "\t" v }'
    done

    # flags
    for proj in "${PROJECTS[@]}"; do
      f="${bdir}/${proj}/build.ninja"
      [ -f "${f}" ] || continue
      grep -E '^[[:space:]]+(FLAGS|DEFINES|INCLUDES|LANGUAGE_COMPILE_FLAGS|LINK_FLAGS|LINK_LIBRARIES) = ' "${f}" \
        | sed 's/\$:/:/g; s/\$ / /g' | norm "${nsed}" \
        | awk -v p="${proj}" '{ for (i = 3; i <= NF; i++) print "flags\t" p " " $1 " " $i "\tset" }'
    done | sort -u

    # install tree; headers holding anything make_norm masks are masked before
    # hashing
    if [ -d "${inst}" ]; then
      (cd "${inst}" && find . -type f | sed 's#^\./##' | sort) > "${fdir}/files.txt"
      grep -iE '\.(h|hpp|hxx|inc|inl)$' "${fdir}/files.txt" > "${fdir}/headers.txt"
      (cd "${inst}" && tr '\n' '\0' < "${fdir}/headers.txt" | xargs -0 -r sha1sum) \
        | awk '{ h = $1; sub(/^[0-9a-f]+ [ *]/, ""); print $0 "\t" substr(h, 1, 12) }' > "${fdir}/hashes.tsv"
      (cd "${inst}" && tr '\n' '\0' < "${fdir}/headers.txt" \
        | xargs -0 -r grep -liE 'build-msvc-|VC.Tools.MSVC|Microsoft Visual Studio|msvs[a-z0-9]*[/\\]|DLP_COMPILER_VERSION|-dbg\.lib') \
        > "${fdir}/masked_headers.txt" 2>/dev/null
      while IFS= read -r rel; do
        printf '%s\t%s\n' "${rel}" "$(norm "${nsed}" < "${inst}/${rel}" | sha1sum | cut -c1-12)"
      done < "${fdir}/masked_headers.txt" >> "${fdir}/hashes.tsv"
      awk -F'\t' 'NR == FNR { h[$1] = $2; next }
                  { f = tolower($0); sub(/-dbg\.lib$/, ".lib", f)
                    print "install\tfile " f "\t" (($0 in h) ? h[$0] : "present") }' \
        "${fdir}/hashes.tsv" "${fdir}/files.txt"
    fi
  } > "${fdir}/facts.tsv.tmp"

  # dumpbin from the build's own toolset
  db="$(sed -n 's#^CMAKE_LINKER:FILEPATH=##p' "${bdir}/zendnnl/CMakeCache.txt" | tr -d '\r')"
  db="${db%/*}/dumpbin.exe"
  : > "${fdir}/dlls.tsv"
  if [ -f "${db}" ]; then
    if [ "${link}" = shared ] && [ -f "${inst}/zendnnl/lib/zendnnl.dll" ]; then
      "${db}" -nologo -exports "$(cygpath -w "${inst}/zendnnl/lib/zendnnl.dll")" | tr -d '\r' \
        | awk '
            function api(s) {
              if (substr(s, 1, 1) != "?") return s !~ /^[$_]/
              if (s ~ /^(\?\?|\?\$)/ || index(substr(s, 2), "?$") || index(s, "<lambda_")) return 0
              return index(s, "@zendnnl@@") > 0
            }
            /^ +[0-9]+ +[0-9A-F]+ +[0-9A-F]+ +[^ ]/ { if (api($4)) print "exports\t" $4 "\tset" }' \
        | sort -u >> "${fdir}/facts.tsv.tmp"
    fi
    while IFS= read -r rel; do
      "${db}" -nologo -dependents "$(cygpath -w "${inst}/${rel}")" | tr -d '\r' \
        | awk -v b="$(printf '%s' "${rel}" | tr 'A-Z' 'a-z')" '
            /has the following dependencies/ { on = 1; next }
            /Summary/ { on = 0 }
            on && NF == 1 && tolower($1) ~ /\.dll$/ { print b "\t" tolower($1) }'
    done < <(grep -iE '\.(exe|dll)$' "${fdir}/files.txt" 2>/dev/null) | sort -u > "${fdir}/dlls.tsv"
    awk -F'\t' '{ print "dlls\t" $1 " " $2 "\tset" }' "${fdir}/dlls.tsv" >> "${fdir}/facts.tsv.tmp"
  else
    echo "dumpbin=missing (${db})" >> "${fdir}/info.txt"
  fi
  sort -u "${fdir}/facts.tsv.tmp" > "${fdir}/facts.tsv"
  rm -f "${fdir}/facts.tsv.tmp"

  # C runtime flags of every compiled target: runtimes.tsv (project, target,
  # runtimes, comma separated, outputs), and every library any target links:
  # linked.txt
  : > "${fdir}/runtimes.tsv"; : > "${fdir}/linked.txt"
  for proj in "${PROJECTS[@]}"; do
    f="${bdir}/${proj}/build.ninja"
    [ -f "${f}" ] || continue
    sed 's/\$:/:/g' "${f}" | tr -d '\r' | tr '\\' '/' | awk -v p="${proj}" -v rt="${fdir}/runtimes.tsv" \
                                                          -v ln="${fdir}/linked.txt" '
      function base(s) { sub(/.*\//, "", s); sub(/-dbg\.lib$/, ".lib", s); return tolower(s) }
      match($0, /^build [^:]+: (C|CXX)_COMPILER__(.+)_(Release|Debug|RelWithDebInfo|MinSizeRel|RelWithAssert) /, m) {
        tgt = m[2]; sub(/_unscanned$/, "", tgt); next }
      match($0, /^build ([^:]+): (C|CXX)_[A-Z_]+_LINKER__(.+)_(Release|Debug|RelWithDebInfo|MinSizeRel|RelWithAssert)( |$)/, m) {
        n = split(m[1], o, " ")
        for (i = 1; i <= n; i++) if (o[i] ~ /\.(lib|dll|exe)$/) outs[m[3]] = outs[m[3]] " " base(o[i])
        next }
      /^[ \t]+FLAGS = / && tgt != "" {
        f = ""; for (i = 3; i <= NF; i++) if ($i ~ /^[-\/](MDd|MD|MTd|MT)$/) f = substr($i, 2)
        if (f != "" && index("," r[tgt] ",", "," f ",") == 0) r[tgt] = (r[tgt] == "" ? f : r[tgt] "," f)
        tgt = ""; next }
      /^[ \t]+LINK_LIBRARIES = / {
        for (i = 3; i <= NF; i++) { t = $i; sub(/^\/WHOLEARCHIVE:/, "", t); if (t ~ /\.lib$/) print base(t) >> ln } }
      END { for (t in r) { x = outs[t]; sub(/^ /, "", x); print p "\t" t "\t" r[t] "\t" x >> rt } }'
  done
  sort -u -o "${fdir}/runtimes.tsv" "${fdir}/runtimes.tsv"
  sort -u -o "${fdir}/linked.txt" "${fdir}/linked.txt"

  # build type facts: buildtype.tsv cache rows (project, variable, value),
  # compile rows (project, language, /O /Ob /RTC, debug info, NDEBUG, count,
  # example file) and debuginfo rows (installed file, yes/no)
  {
    for f in "${bdir}/CMakeCache.txt" "${bdir}"/*/CMakeCache.txt; do
      [ -f "${f}" ] || continue
      proj="${f%/CMakeCache.txt}"; proj="${proj#"${bdir}"}"; proj="${proj#/}"
      tr -d '\r' < "${f}" \
        | sed -nE "s#^(CMAKE_BUILD_TYPE|ZENDNNL_BUILD_TYPE):[A-Z]+=(.*)\$#cache\t${proj:-top}\t\1\t\2#p"
    done | sort
    for f in "${bdir}"/*/build.ninja; do
      [ -f "${f}" ] || continue
      sed 's/\$:/:/g' "${f}" | tr -d '\r' | tr '\\' '/' | awk -v p="$(basename "$(dirname "${f}")")" '
        # cl reads DEFINES before FLAGS (rules.ninja); no /O means /Od.
        function scan(s,    t, n, i, x) {
          n = split(s, t, " ")
          for (i = 1; i <= n; i++) {
            x = t[i]; sub(/^-/, "/", x)
            if (x ~ /^\/O[12xd]$/) o = x
            else if (x ~ /^\/Ob[0-3]$/) ob = " " x
            else if (x ~ /^\/RTC[1csu]+$/) rtc = " " x
            else if (x ~ /^\/(Zi|Z7|ZI)$/) dbg = "yes"
            else if (x ~ /^\/DNDEBUG(=|$)/ || (prev == "/D" && x ~ /^NDEBUG(=|$)/)) nd = "yes"
            else if (x == "/UNDEBUG" || (prev == "/U" && x == "NDEBUG")) nd = "no"
            prev = x
          }
        }
        function flush(    k) {
          if (lang == "") return
          o = "/Od"; ob = ""; rtc = ""; dbg = "no"; nd = "no"; prev = ""
          scan(defs); prev = ""; scan(flags)
          k = p "\t" lang "\t" o ob rtc "\t" dbg "\t" nd
          cnt[k]++; if (!(k in ex)) ex[k] = src
          lang = ""
        }
        match($0, /^build [^:]+: (C|CXX)_COMPILER__[^ ]+ +([^ ]+)/, m) {
          flush(); lang = m[1]; src = m[2]; defs = ""; flags = ""; next }
        /^[^ \t]/ { flush(); next }
        lang != "" && /^[ \t]+DEFINES = / { defs = $0; sub(/^[ \t]+DEFINES = /, "", defs); next }
        lang != "" && /^[ \t]+FLAGS = / { flags = $0; sub(/^[ \t]+FLAGS = /, "", flags); next }
        END { flush(); for (k in cnt) print "compile\t" k "\t" cnt[k] "\t" ex[k] }'
    done | norm "${nsed}" | sort
    if [ -f "${db}" ]; then
      for rel in gtests/gtests.exe zendnnl/lib/zendnnl.dll zendnnl/lib/zendnnl_archive.lib; do
        [ -f "${inst}/${rel}" ] || continue
        if [ "${rel##*.}" = lib ]; then
          has="$("${db}" -nologo -summary "$(cygpath -w "${inst}/${rel}")" | grep -cF '.debug$T')"
        else
          has="$("${db}" -nologo -headers "$(cygpath -w "${inst}/${rel}")" | tr -d '\r' \
                 | grep -cE '^ +[0-9A-F]+ +cv +[0-9A-F]+ ')"
        fi
        printf 'debuginfo\t%s\t%s\n' "${rel}" "$([ "${has}" -gt 0 ] && echo yes || echo no)"
      done
    fi
  } > "${fdir}/buildtype.tsv"

  # warnings: "<file>:<line> <code>", or "<tool> <code> <message>" without a location
  : > "${fdir}/warnings.txt"
  if [ -n "${log}" ] && [ -f "${log}" ]; then
    grep -E 'warning [A-Z]+[0-9]+' "${log}" | norm "${nsed}" \
      | sed -E 's/^[[:space:]]+//' \
      | awk '{
          if (match($0, /^(.+)\(([0-9]+)(,[0-9]+)?\) ?: warning ([A-Z]+[0-9]+)/, m))
            print tolower(m[1]) ":" m[2] " " m[4]
          else if (match($0, /warning ([A-Z]+[0-9]+)/, m))
            print m[1] " " $0
        }' | sort -u > "${fdir}/warnings.txt"
  fi
}

# --------------------------------------------------------------------------
# comparison

# diff_facts <a facts> <b facts>: "<category> <key>\t<a value>\t<b value>"
diff_facts() {
  awk -F'\t' 'NR == FNR { a[$1 " " $2] = $3; next }
              { k = $1 " " $2; seen[k] = 1
                if (!(k in a)) print k "\t<none>\t" $3
                else if (a[k] != $3) print k "\t" a[k] "\t" $3 }
              END { for (k in a) if (!(k in seen)) print k "\t" a[k] "\t<none>" }' "$1" "$2" | sort
}

# classify <axis>: reads diff_facts output, prefixes each line with E or U.
classify() {
  local -n pats="EXPECTED_$1"
  PATS="$(printf '%s\n' "${pats[@]+"${pats[@]}"}")" awk -F'\t' '
    BEGIN { n = split(ENVIRON["PATS"], p, "\n"); np = 0; for (i = 1; i <= n; i++) if (p[i] != "") q[++np] = p[i] }
    { e = "U"; for (i = 1; i <= np; i++) if ($1 ~ q[i]) { e = "E"; break }
      print e "\t" $0 }'
}

# list_items <file> <max>: indented, truncated listing of diff lines
list_items() {
  awk -F'\t' -v max="$2" 'max == 0 || NR <= max {
      a = ($2 == "set") ? "present" : $2; b = ($3 == "set") ? "present" : $3
      printf "      %s\n          %s  ->  %s\n", $1, a, b }
    END { if (max > 0 && NR > max) printf "      ... %d more (all are in the diffs file below)\n", NR - max }' "$1"
}

STATUS_FAIL=0
STATUS_SRC=0

# same_source <commit a> <commit b>: true if the two builds compiled the same
# source, i.e. the commits match or differ only in scripts/, docs/ or *.md,
# and any uncommitted source changes are identical.
same_source() {
  case "$1 $2 " in *unknown*|*+dirty\ *) return 1 ;; esac
  [ "$1" = "$2" ] && return 0
  case "$1$2" in *+dirty*) return 1 ;; esac
  git -C "${ZENDNN_DIR}" diff --quiet "$1" "$2" -- . ':(exclude)scripts' ':(exclude)docs' \
    ':(exclude)*.md' 2>/dev/null
}

# compare <group> <axis> <label a> <label b>
compare() {
  local group="$1" axis="$2" a="$3" b="$4"
  local fa="${OUT_DIR}/facts/${a}" fb="${OUT_DIR}/facts/${b}" tmp="${OUT_DIR}/tmp"
  local ca cb nu ne status detail
  mkdir -p "${tmp}"
  diff_facts "${fa}/facts.tsv" "${fb}/facts.tsv" | classify "${axis}" > "${tmp}/diff.tsv"
  mkdir -p "${OUT_DIR}/diffs"
  { printf 'kind\tkey\t%s\t%s\n' "${a}" "${b}"
    sed 's/^E\t/expected\t/; s/^U\t/unexpected\t/' "${tmp}/diff.tsv"; } \
    > "${OUT_DIR}/diffs/${group}_${a}_vs_${b}.tsv"
  grep '^U' "${tmp}/diff.tsv" | cut -f2- > "${tmp}/unexpected.tsv"
  grep '^E' "${tmp}/diff.tsv" | cut -f2- > "${tmp}/expected.tsv"
  nu="$(wc -l < "${tmp}/unexpected.tsv")"; ne="$(wc -l < "${tmp}/expected.tsv")"
  ca="$(sed -n 's/^commit=//p' "${fa}/info.txt")"; cb="$(sed -n 's/^commit=//p' "${fb}/info.txt")"
  if ! same_source "${ca}" "${cb}"; then
    status=SOURCE_DIFFERS; detail="commits $(short_commit "${ca}") vs $(short_commit "${cb}")"; STATUS_SRC=1
  elif [ "${nu}" -gt 0 ]; then
    status=FAIL; detail="$(cut -f1 "${tmp}/unexpected.tsv" | cut -d' ' -f1 | sort | uniq -c \
                           | awk '{ printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2 }')"
    STATUS_FAIL=1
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
  printf '  %-14s %-34s %-34s %s\n' "${status}" "${a}" "${b}" "${detail}"
}

# compare_warnings <label a> <label b>
compare_warnings() {
  local a="$1" b="$2" fa="${OUT_DIR}/facts/$1" fb="${OUT_DIR}/facts/$2" tmp="${OUT_DIR}/tmp"
  local na nb nnew ngone status detail
  mkdir -p "${tmp}"
  comm -13 "${fa}/warnings.txt" "${fb}/warnings.txt" > "${tmp}/new.txt"
  comm -23 "${fa}/warnings.txt" "${fb}/warnings.txt" > "${tmp}/gone.txt"
  na="$(wc -l < "${fa}/warnings.txt")"; nb="$(wc -l < "${fb}/warnings.txt")"
  nnew="$(wc -l < "${tmp}/new.txt")"; ngone="$(wc -l < "${tmp}/gone.txt")"
  if grep -qx 'build_log=none' "${fa}/info.txt" "${fb}/info.txt"; then
    status=NOLOG; detail="no build log found for one of the builds"
  elif ! same_source "$(sed -n 's/^commit=//p' "${fa}/info.txt")" "$(sed -n 's/^commit=//p' "${fb}/info.txt")"; then
    status=SOURCE_DIFFERS; detail="${na} vs ${nb} warnings"; STATUS_SRC=1
  elif [ "${nnew}" -gt 0 ]; then
    status=WARN; detail="${na} -> ${nb} warnings, ${nnew} new, ${ngone} gone"
  else
    status=PASS; detail="${na} -> ${nb} warnings, ${ngone} gone"
  fi
  printf 'warnings\t%s\t%s\t%s\t%s\t%s\t%s\n' "${a}" "${b}" "${status}" "${nnew}" "${ngone}" "${detail}" >> "${SUMMARY}"
  {
    echo "[${status}] warnings: ${a} vs ${b}  (${detail})"
    echo "    new warnings by code:"
    awk '{ print ($1 ~ /^[A-Z]+[0-9]+$/) ? $1 : $2 }' "${tmp}/new.txt" | sort | uniq -c | sort -rn \
      | awk '{ printf "      %s x%s\n", $2, $1 }'
    if [ "${MAX_ITEMS}" -eq 0 ]; then
      echo "    new warnings:"
      sed 's/^/      /' "${tmp}/new.txt"
    else
      echo "    new warnings (first ${MAX_ITEMS}):"
      head -n "${MAX_ITEMS}" "${tmp}/new.txt" | sed 's/^/      /'
    fi
    echo "    gone by code:"
    awk '{ print ($1 ~ /^[A-Z]+[0-9]+$/) ? $1 : $2 }' "${tmp}/gone.txt" | sort | uniq -c | sort -rn \
      | awk '{ printf "      %s x%s\n", $2, $1 }'
    echo
  } >> "${REPORT}"
  printf '  %-14s %-34s %-34s %s\n' "${status}" "${a}" "${b}" "${detail}"
}

# check_build_type <label> <build type>
check_build_type() {
  local label="$1" btype="$2" fdir="${OUT_DIR}/facts/$1" problems=()
  local bt="${OUT_DIR}/facts/$1/buildtype.tsv" name opt dbg nd p v bad rel has cfg
  local -a typed=() as_release=()
  case "${btype}" in
    release)        name=Release;        opt="/O2 /Ob2";       dbg=no;  nd=yes ;;
    relwithdebinfo) name=RelWithDebInfo; opt="/O2 /Ob1";       dbg=yes; nd=yes ;;
    debug)          name=Debug;          opt="/Od /Ob0 /RTC1"; dbg=yes; nd=no ;;
    minsizerel)     name=MinSizeRel;     opt="/O1 /Ob1";       dbg=no;  nd=yes ;;
    relwithassert)  name=RelWithAssert;  opt="/O2 /Ob2";       dbg=no;  nd=no ;;
  esac
  for p in "${TYPED_PROJECTS[@]}"; do
    if [ "${p}" = aoclutils ] && [[ " ${AOCLUTILS_RELEASE_TYPES[*]} " == *" ${btype} "* ]]; then
      as_release+=("${p}")
    else
      typed+=("${p}")
    fi
  done
  cache_of() {
    awk -F'\t' -v p="$1" -v k="$2" '$1 == "cache" && $2 == p && $3 == k { v = $4; f = 1 }
                                    END { print f ? v : "<none>" }' "${bt}"
  }
  # bad_compiles <projects> <opt> <debug info> <NDEBUG>
  bad_compiles() {
    awk -F'\t' -v projs=" $1 " -v o="$2" -v g="$3" -v n="$4" '
      $1 == "compile" && index(projs, " " $2 " ") && !($4 == o && $5 == g && $6 == n) {
        printf "%s%s %s: %d with %s%s%s (e.g. %s)", (k++ ? ", " : ""), $2, $3, $7, $4,
               ($5 == "yes" ? " /Zi" : ""), ($6 == "yes" ? " /DNDEBUG" : ""), $8 }' "${bt}"
  }
  v="$(cache_of top ZENDNNL_BUILD_TYPE)"
  [ "${v}" = "${name}" ] || problems+=("ZENDNNL_BUILD_TYPE is '${v}', expected ${name}")
  for p in "${typed[@]}" "${as_release[@]+"${as_release[@]}"}" "${RELEASE_PROJECTS[@]}"; do
    v="$(cache_of "${p}" CMAKE_BUILD_TYPE)"
    [ "${v}" = "<none>" ] && [ "${p}" != zendnnl ] && continue
    if [[ " ${typed[*]} " == *" ${p} "* ]]; then
      [ "${v}" = "${name}" ] || problems+=("${p} CMAKE_BUILD_TYPE is '${v}', expected ${name}")
    elif [[ " ${as_release[*]+"${as_release[*]}"} " == *" ${p} "* ]]; then
      [ "${v}" = Release ] || problems+=("${p} CMAKE_BUILD_TYPE is '${v}', expected Release in ${name} builds")
    else
      [ "${v}" = Release ] || problems+=("${p} CMAKE_BUILD_TYPE is '${v}', expected Release in every build type")
    fi
  done
  bad="$(bad_compiles "${typed[*]}" "${opt}" "${dbg}" "${nd}")"
  [ -n "${bad}" ] && problems+=("compile statements without the ${name} flags: ${bad}")
  if [ "${#as_release[@]}" -gt 0 ]; then
    bad="$(bad_compiles "${as_release[*]}" "/O2 /Ob2" no yes)"
    [ -n "${bad}" ] && problems+=("compile statements without the Release flags: ${bad}")
  fi
  grep -q $'^compile\tzendnnl\t' "${bt}" \
    || problems+=("no zendnnl compile statements found in <build>/zendnnl/build.ninja")
  grep -q $'^debuginfo\tgtests/gtests.exe\t' "${bt}" || problems+=("gtests/gtests.exe not checked for debug info")
  while IFS=$'\t' read -r _ rel has; do
    case "${btype}:${has}" in
      release:yes|minsizerel:yes|relwithassert:yes) problems+=("${rel} has debug info") ;;
      debug:no|relwithdebinfo:no) problems+=("${rel} has no debug info") ;;
    esac
  done < <(grep $'^debuginfo\t' "${bt}")
  cfg="$(grep -iE '^zendnnl/lib/cmake/zendnnl_targets-[a-z]+\.cmake$' "${fdir}/files.txt" | paste -sd' ' -)"
  [ "${cfg}" = "zendnnl/lib/cmake/zendnnl_targets-${btype}.cmake" ] \
    || problems+=("installed zendnnl CMake config is '${cfg:-none}', expected zendnnl_targets-${btype}.cmake")
  local status=PASS detail
  [ "${#problems[@]}" -eq 0 ] || { status=FAIL; STATUS_FAIL=1; }
  detail="$(printf '%s; ' "${problems[@]+"${problems[@]}"}")"
  detail="${detail%; }"
  printf 'buildtype\t%s\t-\t%s\t%s\t0\t%s\n' "${label}" "${status}" "${#problems[@]}" "${detail}" >> "${SUMMARY}"
  {
    echo "[${status}] buildtype: ${label} (${name}: ${opt}$([ "${dbg}" = yes ] && echo ' /Zi')$([ "${nd}" = yes ] && echo ' /DNDEBUG'))"
    echo "    build types: $(awk -F'\t' '$1 == "cache" && $4 != "" { printf "%s%s %s=%s", (k++ ? ", " : ""), $2, $3, $4 }' "${bt}")"
    awk -F'\t' '$1 == "compile" { printf "    compiled %s %s: %d with %s%s%s\n", $2, $3, $7, $4,
                                    ($5 == "yes" ? " /Zi" : ""), ($6 == "yes" ? " /DNDEBUG" : "") }' "${bt}"
    echo "    debug info: $(awk -F'\t' '$1 == "debuginfo" { printf "%s%s=%s", (k++ ? " " : ""), $2, $3 }' "${bt}")"
    [ "${#problems[@]}" -eq 0 ] || printf '    %s\n' "${problems[@]}"
    echo
  } >> "${REPORT}"
  printf '  %-14s %-34s %s\n' "${status}" "${label}" "${detail}"
}

# check_single <label> <build type> <link>
check_single() {
  local label="$1" btype="$2" link="$3" fdir="${OUT_DIR}/facts/$1" problems=() notes=()
  local want bad f
  [ "${btype}" = debug ] && want=MDd || want=MD
  bad="$(awk -F'\t' 'index($3, ",") { printf "%s%s/%s=%s", (k++ ? ", " : ""), $1, $2, $3 }' "${fdir}/runtimes.tsv")"
  [ -n "${bad}" ] && problems+=("more than one runtime in one target: ${bad}")
  # A target with another runtime fails if anything links its library, and is
  # only noted if its library is merely installed.
  bad="$(awk -F'\t' -v w="${want}" 'NR == FNR { l[$1] = 1; next }
           $3 != w && !index($3, ",") { used = ($4 == ""); n = split($4, o, " "); for (i = 1; i <= n; i++) if (o[i] in l) used = 1
                     if (used) printf "%s%s/%s=%s", (k++ ? ", " : ""), $1, $2, $3 }' \
           "${fdir}/linked.txt" "${fdir}/runtimes.tsv")"
  [ -n "${bad}" ] && problems+=("runtime not ${want} in linked targets: ${bad}")
  bad="$(awk -F'\t' -v w="${want}" 'NR == FNR { l[$1] = 1; next }
           $3 != w && !index($3, ",") && $4 != "" { used = 0; n = split($4, o, " "); for (i = 1; i <= n; i++) if (o[i] in l) used = 1
                                 if (!used) printf "%s%s/%s=%s (%s)", (k++ ? ", " : ""), $1, $2, $3, $4 }' \
           "${fdir}/linked.txt" "${fdir}/runtimes.tsv")"
  [ -n "${bad}" ] && notes+=("runtime not ${want} in targets nothing links: ${bad}")
  [ -s "${fdir}/runtimes.tsv" ] || problems+=("no runtime flags found in build.ninja")
  if grep -q '^dumpbin=missing' "${fdir}/info.txt"; then
    problems+=("dumpbin not found, installed binaries not checked")
  elif [ "${btype}" = debug ]; then
    bad="$(awk -F'\t' '$2 ~ /^(msvcp140|msvcp140_[0-9]+|vcruntime140|vcruntime140_1|ucrtbase|vcomp140|concrt140)\.dll$|^api-ms-win-crt-/ {
             print $1 }' "${fdir}/dlls.tsv" | sort -u | paste -sd, -)"
    [ -n "${bad}" ] && problems+=("release C runtime loaded by: ${bad}")
  else
    bad="$(awk -F'\t' '$2 ~ /^(msvcp140|msvcp140_[0-9]+|vcruntime140|vcruntime140_1|ucrtbase|vcomp140|concrt140)d\.dll$/ {
             print $1 }' "${fdir}/dlls.tsv" | sort -u | paste -sd, -)"
    [ -n "${bad}" ] && problems+=("debug C runtime loaded by: ${bad}")
  fi
  for f in gtests/gtests.exe $( [ "${link}" = shared ] && echo zendnnl/lib/zendnnl.dll zendnnl/lib/zendnnl.lib \
                                                        || echo zendnnl/lib/zendnnl_archive.lib ); do
    grep -qxi "${f}" "${fdir}/files.txt" 2>/dev/null || problems+=("not installed: ${f}")
  done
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
    echo "    runtime flags: $(cut -f3 "${fdir}/runtimes.tsv" | sort | uniq -c \
                             | awk '{ printf "%s%s x%s", (NR > 1 ? ", " : ""), $2, $1 }') in $(wc -l < "${fdir}/runtimes.tsv") targets"
    echo "    C runtime DLLs: $(awk -F'\t' '$2 ~ /^(msvcp|vcruntime|ucrtbase|vcomp|concrt)/ { print $2 }' \
                              "${fdir}/dlls.tsv" | sort -u | paste -sd' ' -)"
    printf '    %s\n' "${problems[@]+"${problems[@]}"}" "${notes[@]+"${notes[@]}"}"
    echo
  } >> "${REPORT}"
  printf '  %-14s %-34s %s\n' "${status}" "${label}" "${detail}"
}

# --------------------------------------------------------------------------
# main

cd "${ZENDNN_DIR}" || exit 1
declare -A DIR_OF=([none]="") SKIPPED_WHY=()
for d in build-msvc-*; do
  [[ "${d}" =~ ^build-msvc-(static|shared)-(release|debug|relwithdebinfo|minsizerel|relwithassert)-(19[0-9]{2})$ ]] || continue
  if [ ! -f "${d}/zendnnl/CMakeCache.txt" ]; then
    SKIPPED_WHY["${d}"]="zendnnl was never configured (a dependency failed to build, or the build stopped earlier); not compared"
  elif [ ! -f "${d}/install/gtests/gtests.exe" ]; then
    SKIPPED_WHY["${d}"]="no install/gtests/gtests.exe (the build failed or did not finish); not compared"
  else
    DIR_OF["${BASH_REMATCH[3]} ${BASH_REMATCH[2]} ${BASH_REMATCH[1]}"]="${d}"
  fi
done
unset 'DIR_OF[none]'
if [ "${#DIR_OF[@]}" -eq 0 ]; then
  echo "error: no complete build-msvc-* builds found under ${ZENDNN_DIR}" >&2
  for d in $(printf '%s\n' "${!SKIPPED_WHY[@]}" | sort); do echo "  ${d}: ${SKIPPED_WHY[${d}]}" >&2; done
  exit 1
fi
mapfile -t FOUND < <(printf '%s\n' "${!DIR_OF[@]}" | cut -d' ' -f1 | sort -u)
for v in ${COMPILERS}; do
  [[ " ${FOUND[*]} " == *" ${v} "* ]] \
    || { echo "error: no complete builds for compiler ${v} (found: ${FOUND[*]})" >&2; exit 1; }
done
if [ -n "${REFERENCE}" ] && [[ " ${FOUND[*]} " != *" ${REFERENCE} "* ]]; then
  echo "error: no complete builds for reference compiler ${REFERENCE} (found: ${FOUND[*]})" >&2
  exit 1
fi
REFERENCE="${REFERENCE:-${FOUND[0]}}"
if [ -n "${COMPILERS}" ]; then
  for k in "${!DIR_OF[@]}"; do
    [[ " ${COMPILERS} ${REFERENCE} " == *" ${k%% *} "* ]] || unset 'DIR_OF[$k]'
  done
  for d in "${!SKIPPED_WHY[@]}"; do
    [[ " ${COMPILERS} ${REFERENCE} " == *" ${d##*-} "* ]] || unset 'SKIPPED_WHY[$d]'
  done
fi
mapfile -t KEYS < <(printf '%s\n' "${!DIR_OF[@]}" | sort)
mapfile -t VERSIONS < <(printf '%s\n' "${KEYS[@]}" | cut -d' ' -f1 | sort -u)
label_of() { echo "msvc${1}_${3}_${2}"; }
have() { [ -n "${DIR_OF["$1 $2 $3"]:-}" ]; }

mkdir -p "${OUT_DIR}" || exit 1
printf 'group\ta\tb\tstatus\tunexpected\texpected\tdetail\n' > "${SUMMARY}"
{
  echo "ZenDNN MSVC compiler sweep: build comparison"
  echo "started=$(ts) reference=${REFERENCE} dir=${ZENDNN_DIR}"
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
  collect "${ZENDNN_DIR}/${DIR_OF[${k}]}" "${label}" "${OUT_DIR}/facts/${label}" "${link}"
  printf '  %-34s %-40s commit=%s\n' "${label}" "${DIR_OF[${k}]}" \
    "$(short_commit "$(sed -n 's/^commit=//p' "${OUT_DIR}/facts/${label}/info.txt")")"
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
  check_single "$(label_of "${ver}" "${btype}" "${link}")" "${btype}" "${link}"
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

echo "[$(ts)] compiler: vs ${REFERENCE}"
for btype in "${BUILD_TYPES[@]}"; do
  for link in static shared; do
    have "${REFERENCE}" "${btype}" "${link}" || continue
    for ver in "${VERSIONS[@]}"; do
      [ "${ver}" != "${REFERENCE}" ] && have "${ver}" "${btype}" "${link}" || continue
      compare compiler compiler "$(label_of "${REFERENCE}" "${btype}" "${link}")" "$(label_of "${ver}" "${btype}" "${link}")"
    done
  done
done

echo "[$(ts)] warnings: vs ${REFERENCE}"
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
