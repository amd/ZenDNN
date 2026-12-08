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
# Build ZenDNN with each MSVC compiler in turn, as a static archive
# (ZENDNNL_LIB_BUILD_ARCHIVE=ON, ZENDNNL_LIB_BUILD_SHARED=OFF) and as a shared
# library (ZENDNNL_LIB_BUILD_ARCHIVE=OFF, ZENDNNL_LIB_BUILD_SHARED=ON), in one
# or more build types, one build directory per library type, build type and
# compiler. Build directories are kept after the sweep.
#
# USAGE (Git Bash):
#
#     scripts/compiler_sweep/msvc/run_msvc_compiler_sweep.sh [-t|--build-type TYPE]... [VERSION]...
#
#     TYPE is Release, Debug, RelWithDebInfo, MinSizeRel, RelWithAssert or all
#     (case-insensitive); repeat
#     the option or give a comma-separated list. VERSION is a compiler such as
#     1943 (default: 1943 1944 1950 1951 1952).
#
#     scripts/compiler_sweep/msvc/run_msvc_compiler_sweep.sh                     # Release, static then shared
#     scripts/compiler_sweep/msvc/run_msvc_compiler_sweep.sh -t all              # every build type
#     scripts/compiler_sweep/msvc/run_msvc_compiler_sweep.sh -t debug,relwithdebinfo 1950
#     LINKS=static scripts/compiler_sweep/msvc/run_msvc_compiler_sweep.sh 1950   # one compiler, static
#
# CONFIGURATION (all optional; export before running):
#
#     BUILD_TYPES    build types when no --build-type is given, in the same form
#                    (default: Release)
#     LINKS          library types to sweep, in order, space or comma separated:
#                    "static", "shared" or "static shared" (default: "static shared")
#     CMAKE          cmake.exe to use (default: cmake.exe or cmake on PATH once
#                    the compiler's MSVC environment is loaded)
#     NINJA          ninja.exe to use (default: ninja.exe or ninja on PATH, the
#                    same way)
#     JOBS           parallel build jobs, also passed as ZENDNNL_BUILD_SYS_NPROC
#                    to each dependency sub-build (default: nproc)
#     MSVCENV_DIR    folder holding msvcenv_<ver>.bat, a wrapper per compiler
#                    that sets up its MSVC environment (default: C:/msvcenv);
#                    see MSVC ENVIRONMENT below
#     SWEEP_LOG_DIR  log folder (default: <ZenDNN>/compiler_sweep_logs/<timestamp>)
#     DRY_RUN=1      load and check each compiler and print the commands, but do
#                    not configure or build
#
# MSVC ENVIRONMENT:
#
# msvcenv_<ver>.bat files are host-specific and not in the repo. Each one is
# passed to scripts/load_msvc.sh as MSVCENV_BAT, which runs it in cmd as
# "call <bat> >nul 2>&1 && set" and imports the variables it leaves set. It
# must set up the x64 toolset of that one compiler (e.g. call vcvars64.bat of
# the Visual Studio or Build Tools install holding it, or vcvarsall.bat x64
# -vcvars_ver=14.<minor>), leave that version's cl first on PATH, and set
# WindowsSDKVersion, INCLUDE and LIB, plus the SDK bin folder on PATH, if vcvars
# does not find the Windows SDK itself. It must end with errorlevel 0. Example
# for 19.43:
#
#     @echo off
#     call "<VS root>\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
#
# Each build checks that cl reports version 19.<minor> and records the loaded
# environment in its env log.
#
# OUTPUT, for each library type <link> (static or shared), build type <type>
# (release, debug, relwithdebinfo, minsizerel or relwithassert) and compiler <ver>:
#
#     <ZenDNN>/build-msvc-<link>-<type>-<ver>/          build tree (install tree in ./install;
#                                                       sweep_build_info.txt: commit and logs)
#     <log dir>/msvc<ver>_<link>_<type>_env.log         cl, Windows SDK, cmake, ninja, commit,
#                                                       MSVC toolset, INCLUDE, LIB, LIBPATH, PATH
#     <log dir>/msvc<ver>_<link>_<type>_configure.log   cmake configure output
#     <log dir>/msvc<ver>_<link>_<type>_build.log       cmake --build output
#     <log dir>/summary.txt                             one result line per build
#
# Builds run library type outermost, then build type, then compiler.
#
# A build whose directory already exists is SKIPPED rather than deleted or
# built over, so every result comes from a fresh tree. Each build runs in its
# own subshell so one MSVC environment never leaks into the next. A failure is
# recorded and the sweep continues with the next build.
#
# Exit code: 0 if every requested build succeeded (or checked, with DRY_RUN=1),
# 1 otherwise.
# *******************************************************************************

set -u

ZENDNN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LINKS="${LINKS:-static shared}"
LINKS="${LINKS//,/ }"
CMAKE="${CMAKE:-}"
NINJA="${NINJA:-}"
JOBS="${JOBS:-$(nproc)}"
MSVCENV_DIR="${MSVCENV_DIR:-C:/msvcenv}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="${SWEEP_LOG_DIR:-${ZENDNN_DIR}/compiler_sweep_logs/$(date +%Y%m%d_%H%M%S)}"
SUMMARY="${LOG_DIR}/summary.txt"
ALL_BUILD_TYPES=(Release Debug RelWithDebInfo MinSizeRel RelWithAssert)

usage() {
  cat <<EOF
usage: $(basename "$0") [-t|--build-type TYPE]... [VERSION]...

  -t, --build-type TYPE  Release, Debug, RelWithDebInfo, MinSizeRel, RelWithAssert
                         or all (case-insensitive); repeat or comma-separate (default: \$BUILD_TYPES or Release)
  -h, --help             show this help
  VERSION                compiler to build with, e.g. 1943
                         (default: 1943 1944 1950 1951 1952)
EOF
}

# Expand a list of build type names (comma or space separated, "all" allowed)
# into canonical CMake names, in the order given and without repeats.
parse_build_types() {
  local t n
  BUILD_TYPE_LIST=()
  for t in ${1//,/ }; do
    case "${t,,}" in
      all)            set -- "${ALL_BUILD_TYPES[@]}" ;;
      release)        set -- Release ;;
      debug)          set -- Debug ;;
      relwithdebinfo) set -- RelWithDebInfo ;;
      minsizerel)     set -- MinSizeRel ;;
      relwithassert)  set -- RelWithAssert ;;
      *)
        echo "error: unknown build type '${t}' (use Release, Debug, RelWithDebInfo, MinSizeRel, RelWithAssert or all)" >&2
        return 1 ;;
    esac
    for n in "$@"; do
      [[ " ${BUILD_TYPE_LIST[*]} " == *" ${n} "* ]] || BUILD_TYPE_LIST+=("${n}")
    done
  done
  [ "${#BUILD_TYPE_LIST[@]}" -gt 0 ] || { echo "error: no build type given" >&2; return 1; }
}

build_types_arg=""
VERSIONS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    -t|--build-type)
      [ "$#" -ge 2 ] || { echo "error: $1 needs a value" >&2; usage >&2; exit 1; }
      build_types_arg+=" $2"; shift 2 ;;
    --build-type=*) build_types_arg+=" ${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "error: unknown option $1" >&2; usage >&2; exit 1 ;;
    *) VERSIONS+=("$1"); shift ;;
  esac
done
parse_build_types "${build_types_arg:-${BUILD_TYPES:-Release}}" || exit 1
[ "${#VERSIONS[@]}" -gt 0 ] || VERSIONS=(1943 1944 1950 1951 1952)

CONFIGURE_ARGS=(
  -G Ninja
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl
  -DZENDNNL_BUILD_SYS_NPROC="${JOBS}"
  -DZENDNNL_DEPENDS_ONEDNN=ON
  -DZENDNNL_BUILD_GTEST=ON
  -DZENDNNL_BUILD_AI_GTESTS=ON
  -DZENDNNL_BUILD_BENCHDNN=ON
  -DZENDNNL_DEPENDS_PARLOOPER=OFF
  -DZENDNNL_DEPENDS_FBGEMM=OFF
)

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# First line of a log that looks like the real failure.
first_error() {
  grep -m1 -E 'error [A-Z]+[0-9]+|fatal error|CMake Error|FAILED:|LINK : fatal' "$1" 2>/dev/null \
    | tr -d '\r'
}

# INCLUDE, LIB, LIBPATH and PATH entries under an MSVC toolset folder other
# than 14.<minor>.* (the toolset of cl 19.<minor>), one per line.
foreign_toolset_entries() {
  { tr ';' '\n' <<< "${INCLUDE:-};${LIB:-};${LIBPATH:-}"; tr ':' '\n' <<< "${PATH}"; } \
    | tr '\\' '/' | grep -iE '/VC/Tools/MSVC/[0-9]' \
    | grep -viE "/VC/Tools/MSVC/14\.$1\.[0-9]+(/|$)" | sort -u
}

# Hash of the uncommitted changes to tracked files outside scripts/, docs/ and
# *.md (what the compare script counts as source), "none", or "unknown" if git
# cannot tell.
source_diff() {
  local pathspec=(-- . ':(exclude)scripts' ':(exclude)docs' ':(exclude)*.md')
  git diff --quiet HEAD "${pathspec[@]}" 2>/dev/null
  case $? in
    0) echo none ;;
    1) git diff --binary HEAD "${pathspec[@]}" 2>/dev/null | sha1sum | cut -c1-12 ;;
    *) echo unknown ;;
  esac
}

# record <ver> <status> <cl version> <configure time> <build time> <detail>
record() {
  printf '%-6s %-14s %-5s %-8s cl=%-12s configure=%-7s build=%-7s %s\n' \
    "${link}" "${btype}" "$@" >> "${SUMMARY}"
}

run_one() {
  local link="$1" btype="$2" ver="$3"
  local tag="${btype,,}"
  local bat="${MSVCENV_DIR}/msvcenv_${ver}.bat"
  local bdir="build-msvc-${link}-${tag}-${ver}"
  local env_log="${LOG_DIR}/msvc${ver}_${link}_${tag}_env.log"
  local cfg_log="${LOG_DIR}/msvc${ver}_${link}_${tag}_configure.log"
  local bld_log="${LOG_DIR}/msvc${ver}_${link}_${tag}_build.log"
  local expect cl_ver t0 rc cfg_s foreign var cmake ninja env_note=""
  local -a args=("${CONFIGURE_ARGS[@]}" -DZENDNNL_BUILD_TYPE="${btype}")

  case "${link}" in
    static) args+=(-DZENDNNL_LIB_BUILD_SHARED=OFF -DZENDNNL_LIB_BUILD_ARCHIVE=ON) ;;
    shared) args+=(-DZENDNNL_LIB_BUILD_SHARED=ON -DZENDNNL_LIB_BUILD_ARCHIVE=OFF) ;;
    *)
      record "${ver}" FAIL - - - "unknown library type '${link}' (use static or shared)"
      return 1 ;;
  esac

  if ! [[ "${ver}" =~ ^19[0-9]{2}$ ]]; then
    record "${ver}" FAIL - - - "not a compiler version (expected e.g. 1943)"
    return 1
  fi
  expect="19.${ver:2:2}"

  if [ ! -f "${bat}" ]; then
    record "${ver}" FAIL - - - "missing ${bat}"
    return 1
  fi
  if [ -e "${bdir}" ] && [ "${DRY_RUN}" != 1 ]; then
    record "${ver}" SKIPPED - - - "${ZENDNN_DIR}/${bdir} already exists"
    return 1
  fi

  export MSVCENV_BAT="${bat}"
  # load_msvc.sh expands WindowsSDKVersion and INCLUDE without defaults, which
  # under set -u would end this subshell before record() writes a row.
  set +u
  source "${ZENDNN_DIR}/scripts/load_msvc.sh" > "${env_log}" 2>&1
  set -u
  cl_ver="$(cl 2>&1 | head -n1 | tr -d '\r' | sed -n 's/.*Version \([0-9.]*\).*/\1/p')"
  cmake="${CMAKE:-$(command -v cmake.exe || command -v cmake)}"
  ninja="${NINJA:-$(command -v ninja.exe || command -v ninja)}"
  args+=(-DCMAKE_MAKE_PROGRAM="${ninja}")
  {
    echo "MSVCENV_BAT=${bat}"
    echo "cl=$(command -v cl) version=${cl_ver}"
    echo "WindowsSDKVersion=${WindowsSDKVersion:-}"
    echo "cmake=${cmake:-not found} $([ -n "${cmake}" ] && "${cmake}" --version | head -n1)"
    echo "ninja=${ninja:-not found} $([ -n "${ninja}" ] && echo "version $("${ninja}" --version)")"
    echo "commit=$(git rev-parse HEAD 2>/dev/null)"
    echo "tracked_changes=$(git status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
    echo "source_diff=$(source_diff)"
    echo "VCToolsVersion=${VCToolsVersion:-}"
    echo "VCToolsInstallDir=${VCToolsInstallDir:-}"
    for var in INCLUDE LIB LIBPATH; do
      echo "${var}:"
      tr ';' '\n' <<< "${!var:-}" | sed '/^$/d; s/^/    /'
    done
    echo "PATH:"
    tr ':' '\n' <<< "${PATH}" | sed '/^$/d; s/^/    /'
  } >> "${env_log}" 2>&1

  foreign="$(foreign_toolset_entries "${ver:2:2}")"
  if [ -n "${foreign}" ]; then
    { echo "foreign MSVC toolset entries:"; sed 's/^/    /' <<< "${foreign}"; } >> "${env_log}"
    env_note=" (warning: $(wc -l <<< "${foreign}") entries from another MSVC toolset)"
  else
    echo "foreign MSVC toolset entries: none" >> "${env_log}"
  fi

  case "${cl_ver}" in
    "${expect}".*) ;;
    *)
      record "${ver}" FAIL "${cl_ver:--}" - - "expected cl ${expect}.x, see ${env_log}${env_note}"
      return 1 ;;
  esac
  [ -n "${env_note}" ] && echo "[$(ts)] ${link} ${btype} ${ver}: WARNING${env_note}"
  if [ -z "${cmake}" ] || [ -z "${ninja}" ]; then
    record "${ver}" FAIL "${cl_ver}" - - \
      "$([ -z "${cmake}" ] && echo 'cmake ')$([ -z "${ninja}" ] && echo 'ninja ')not on PATH after loading MSVC; set CMAKE/NINJA"
    return 1
  fi

  if [ "${DRY_RUN}" = 1 ]; then
    echo "    \"${cmake}\" -S . -B ${bdir} ${args[*]}"
    echo "    \"${cmake}\" --build ${bdir} -j${JOBS}"
    record "${ver}" DRYRUN "${cl_ver}" - - "${env_log}${env_note}"
    return 0
  fi

  echo "[$(ts)] ${link} ${btype} ${ver}: configuring (log: ${cfg_log})"
  t0=${SECONDS}
  {
    echo "+ \"${cmake}\" -S . -B ${bdir} ${args[*]}"
    "${cmake}" -S . -B "${bdir}" "${args[@]}"
  } > "${cfg_log}" 2>&1
  rc=$?
  cfg_s="$((SECONDS - t0))s"
  if [ ${rc} -ne 0 ]; then
    record "${ver}" FAIL "${cl_ver}" "${cfg_s}" - "configure rc=${rc}: $(first_error "${cfg_log}")"
    return 1
  fi
  {
    echo "link=${link}"
    echo "build_type=${btype}"
    echo "compiler=${ver}"
    echo "cl=${cl_ver}"
    echo "commit=$(git rev-parse HEAD 2>/dev/null)"
    echo "tracked_changes=$(git status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
    echo "source_diff=$(source_diff)"
    echo "env_log=${env_log}"
    echo "configure_log=${cfg_log}"
    echo "build_log=${bld_log}"
  } > "${bdir}/sweep_build_info.txt"

  echo "[$(ts)] ${link} ${btype} ${ver}: building (log: ${bld_log})"
  t0=${SECONDS}
  {
    echo "+ \"${cmake}\" --build ${bdir} -j${JOBS}"
    "${cmake}" --build "${bdir}" -j"${JOBS}"
  } > "${bld_log}" 2>&1
  rc=$?
  if [ ${rc} -ne 0 ]; then
    record "${ver}" FAIL "${cl_ver}" "${cfg_s}" "$((SECONDS - t0))s" \
      "build rc=${rc}: $(first_error "${bld_log}")"
    return 1
  fi
  record "${ver}" PASS "${cl_ver}" "${cfg_s}" "$((SECONDS - t0))s" "${ZENDNN_DIR}/${bdir}${env_note}"
}

for var in CMAKE NINJA; do
  if [ -n "${!var}" ] && [ ! -x "${!var}" ]; then
    echo "error: ${var}=${!var} is not found or not executable" >&2
    exit 1
  fi
done

cd "${ZENDNN_DIR}" || exit 1
mkdir -p "${LOG_DIR}" || exit 1

{
  echo "ZenDNN MSVC compiler sweep"
  echo "started=$(ts) commit=$(git rev-parse --short HEAD 2>/dev/null) dir=${ZENDNN_DIR}"
  echo "links=${LINKS} build_types=${BUILD_TYPE_LIST[*]} compilers=${VERSIONS[*]} jobs=${JOBS} dry_run=${DRY_RUN}"
  echo
} > "${SUMMARY}"

echo "logs: ${LOG_DIR}"
failed=0
for link in ${LINKS}; do
  for btype in "${BUILD_TYPE_LIST[@]}"; do
    for ver in "${VERSIONS[@]}"; do
      echo "[$(ts)] ${link} ${btype} ${ver}: start"
      rows="$(wc -l < "${SUMMARY}")"
      ( run_one "${link}" "${btype}" "${ver}" ) || failed=1
      if [ "$(wc -l < "${SUMMARY}")" -eq "${rows}" ]; then
        record "${ver}" FAIL - - - "ended without a result, see ${LOG_DIR}/msvc${ver}_${link}_${btype,,}_env.log"
        failed=1
      fi
      echo "[$(ts)] $(tail -n1 "${SUMMARY}")"
    done
  done
done

{
  echo
  echo "finished=$(ts) result=$([ ${failed} -eq 0 ] && echo PASS || echo FAIL)"
} >> "${SUMMARY}"

echo
cat "${SUMMARY}"
exit ${failed}
