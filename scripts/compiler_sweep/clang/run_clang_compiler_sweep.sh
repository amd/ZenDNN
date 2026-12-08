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
# Build ZenDNN with each Clang compiler in turn, as a static archive
# (ZENDNNL_LIB_BUILD_ARCHIVE=ON, ZENDNNL_LIB_BUILD_SHARED=OFF) and as a shared
# library (ZENDNNL_LIB_BUILD_ARCHIVE=OFF, ZENDNNL_LIB_BUILD_SHARED=ON), in one
# or more build types, one build directory per library type, build type and
# compiler. Build directories are kept after the sweep.
#
# The supported Clang range is 14 to 21. A compiler outside it still builds,
# with a warning in the summary. A default version the host does not have is
# SKIPPED; a version named on the command line that the host does not have is
# a FAIL.
#
# USAGE:
#
#     scripts/compiler_sweep/clang/run_clang_compiler_sweep.sh [-t|--build-type TYPE]... [VERSION]...
#
#     TYPE is Release, Debug, RelWithDebInfo, MinSizeRel, RelWithAssert or all
#     (case-insensitive); repeat
#     the option or give a comma-separated list. VERSION is a Clang major
#     version such as 16 (default: 14 15 16 17 18 19 20 21).
#
#     scripts/compiler_sweep/clang/run_clang_compiler_sweep.sh                     # Release, static then shared
#     scripts/compiler_sweep/clang/run_clang_compiler_sweep.sh -t all              # every build type
#     scripts/compiler_sweep/clang/run_clang_compiler_sweep.sh -t debug,relwithdebinfo 16
#     LINKS=static scripts/compiler_sweep/clang/run_clang_compiler_sweep.sh 14     # one compiler, static
#
# CONFIGURATION (all optional; export before running):
#
#     BUILD_TYPES    build types when no --build-type is given, in the same form
#                    (default: Release)
#     LINKS          library types to sweep, in order, space or comma separated:
#                    "static", "shared" or "static shared" (default: "static shared")
#     CMAKE          cmake to use, 3.26 or newer (default: cmake on PATH)
#     NINJA          ninja to use (default: ninja on PATH)
#     JOBS           parallel build jobs, also passed as ZENDNNL_BUILD_SYS_NPROC
#                    to each dependency sub-build (default: nproc)
#     SWEEP_LOG_DIR  log folder (default: <ZenDNN>/compiler_sweep_logs/<timestamp>)
#     DRY_RUN=1      find and check each compiler and print the commands, but do
#                    not configure or build
#
# Clang <ver> is clang-<ver> and clang++-<ver>. If either is missing, plain
# clang or clang++ is used instead, but only when it reports major version
# <ver>. Clang uses the host's libstdc++ (from the newest GCC installation it
# finds) and LLVM's libomp; both are recorded in the env log, and a clang that
# cannot find libomp.so is flagged there, since the OpenMP link would fail.
# To add versions the host lacks, run
# scripts/compiler_sweep/common/install_compiler_sweep_toolchains.sh and source
# scripts/compiler_sweep/common/compiler_sweep_toolchains_env.sh first.
#
# OUTPUT, for each library type <link> (static or shared), build type <type>
# (release, debug, relwithdebinfo, minsizerel or relwithassert) and compiler <ver>:
#
#     <ZenDNN>/build-clang-<link>-<type>-<ver>/          build tree (install tree in ./install;
#                                                        sweep_build_info.txt: commit and logs)
#     <log dir>/clang<ver>_<link>_<type>_env.log         clang, clang++, GCC installation,
#                                                        libomp, cmake, ninja, ld, commit, and
#                                                        any compiler-affecting environment
#                                                        variables that are set
#     <log dir>/clang<ver>_<link>_<type>_configure.log   cmake configure output
#     <log dir>/clang<ver>_<link>_<type>_build.log       cmake --build output
#     <log dir>/summary.txt                              one result line per build
#
# Builds run library type outermost, then build type, then compiler.
#
# A build whose directory already exists is SKIPPED rather than deleted or
# built over, so every result comes from a fresh tree. Each build runs in its
# own subshell and passes its compiler to cmake explicitly. A failure is
# recorded and the sweep continues with the next build. Do not run two sweeps
# in one checkout at once: every build re-clones its dependencies into the
# shared <ZenDNN>/dependencies folder.
#
# Exit code: 0 if every requested build succeeded (or checked, with DRY_RUN=1),
# 1 otherwise. A default version the host does not have does not fail the sweep.
# *******************************************************************************

set -u

ZENDNN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LINKS="${LINKS:-static shared}"
LINKS="${LINKS//,/ }"
CMAKE="${CMAKE:-$(command -v cmake 2>/dev/null)}"
NINJA="${NINJA:-$(command -v ninja 2>/dev/null)}"
JOBS="${JOBS:-$(nproc)}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="${SWEEP_LOG_DIR:-${ZENDNN_DIR}/compiler_sweep_logs/$(date +%Y%m%d_%H%M%S)}"
SUMMARY="${LOG_DIR}/summary.txt"
ALL_BUILD_TYPES=(Release Debug RelWithDebInfo MinSizeRel RelWithAssert)
DEFAULT_VERSIONS=(14 15 16 17 18 19 20 21)
# Environment variables that change what clang builds, even with the compiler
# passed explicitly. Each env log lists the ones that are set.
FOREIGN_VARS=(CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CPATH C_INCLUDE_PATH
              CPLUS_INCLUDE_PATH LIBRARY_PATH CCC_OVERRIDE_OPTIONS)

usage() {
  cat <<EOF
usage: $(basename "$0") [-t|--build-type TYPE]... [VERSION]...

  -t, --build-type TYPE  Release, Debug, RelWithDebInfo, MinSizeRel, RelWithAssert
                         or all (case-insensitive); repeat or comma-separate (default: \$BUILD_TYPES or Release)
  -h, --help             show this help
  VERSION                Clang major version to build with, e.g. 16
                         (default: ${DEFAULT_VERSIONS[*]})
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
EXPLICIT_VERSIONS=1
if [ "${#VERSIONS[@]}" -eq 0 ]; then
  VERSIONS=("${DEFAULT_VERSIONS[@]}")
  EXPLICIT_VERSIONS=0
fi

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# version_ge <a> <b>: version a is b or newer.
version_ge() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n1)" = "$2" ]; }

# The first compiler, linker or CMake error in a log, with the object that
# failed; the ninja "FAILED:" line alone names only the outer sub-build step.
first_error() {
  local err obj
  err="$(grep -m1 -E ': (fatal )?error: |undefined reference to|CMake Error' "$1" 2>/dev/null)"
  [ -n "${err}" ] || err="$(grep -m1 -E 'FAILED: |ld: |Error [0-9]+' "$1" 2>/dev/null)"
  obj="$(grep -m1 -oE 'FAILED: (\[code=[0-9]+\] )?[^ ]+\.o' "$1" 2>/dev/null | sed -E 's/^FAILED: (\[code=[0-9]+\] )?//')"
  err="${err//${ZENDNN_DIR}\//}"
  printf '%s%s' "${err}" "${obj:+ (in ${obj})}" | tr -d '\r' | cut -c1-400
}

# Version of a clang driver, e.g. 16.0.0 (clang has no -dumpfullversion).
clang_version() {
  "$1" --version 2>/dev/null | sed -n 's/.*clang version \([0-9][0-9.]*\).*/\1/p' | head -n1
}

# Find clang and clang++ for major version $1. Sets CC_BIN, CXX_BIN and CC_VER
# (e.g. 16.0.0); returns 1 if no pair with that major version is found.
find_clang() {
  local ver="$1" cand v
  CC_BIN="" CXX_BIN="" CC_VER=""
  for cand in "clang-${ver}" clang; do
    command -v "${cand}" > /dev/null 2>&1 || continue
    v="$(clang_version "${cand}")"
    if [ "${v%%.*}" = "${ver}" ]; then CC_BIN="${cand}"; CC_VER="${v}"; break; fi
  done
  for cand in "clang++-${ver}" clang++; do
    command -v "${cand}" > /dev/null 2>&1 || continue
    v="$(clang_version "${cand}")"
    if [ "${v%%.*}" = "${ver}" ]; then CXX_BIN="${cand}"; break; fi
  done
  [ -n "${CC_BIN}" ] && [ -n "${CXX_BIN}" ]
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

# record <ver> <status> <clang version> <configure time> <build time> <detail>
record() {
  printf '%-6s %-14s %-3s %-8s clang=%-8s configure=%-7s build=%-7s %s\n' \
    "${link}" "${btype}" "$@" >> "${SUMMARY}"
}

run_one() {
  local link="$1" btype="$2" ver="$3"
  local tag="${btype,,}"
  local bdir="build-clang-${link}-${tag}-${ver}"
  local env_log="${LOG_DIR}/clang${ver}_${link}_${tag}_env.log"
  local cfg_log="${LOG_DIR}/clang${ver}_${link}_${tag}_configure.log"
  local bld_log="${LOG_DIR}/clang${ver}_${link}_${tag}_build.log"
  local probed t0 rc cfg_s foreign var libomp note=""
  local -a args

  case "${link}" in
    static) args=(-DZENDNNL_LIB_BUILD_SHARED=OFF -DZENDNNL_LIB_BUILD_ARCHIVE=ON) ;;
    shared) args=(-DZENDNNL_LIB_BUILD_SHARED=ON -DZENDNNL_LIB_BUILD_ARCHIVE=OFF) ;;
    *)
      record "${ver}" FAIL - - - "unknown library type '${link}' (use static or shared)"
      return 1 ;;
  esac

  if ! [[ "${ver}" =~ ^[0-9]+$ ]]; then
    record "${ver}" FAIL - - - "not a Clang major version (expected e.g. 16)"
    return 1
  fi

  if ! find_clang "${ver}"; then
    if [ "${EXPLICIT_VERSIONS}" = 0 ]; then
      record "${ver}" SKIPPED - - - "no clang-${ver}/clang++-${ver} on $(hostname)"
      return 0
    fi
    record "${ver}" FAIL - - - "no clang-${ver}/clang++-${ver} on $(hostname)"
    return 1
  fi
  if [ "${ver}" -lt 14 ] || [ "${ver}" -gt 21 ]; then
    note=" (warning: clang ${CC_VER} is outside the supported 14 to 21)"
  fi

  if [ -e "${bdir}" ] && [ "${DRY_RUN}" != 1 ]; then
    record "${ver}" SKIPPED "${CC_VER}" - - "${ZENDNN_DIR}/${bdir} already exists"
    return 1
  fi

  args=(
    -G Ninja -DCMAKE_MAKE_PROGRAM="${NINJA}"
    -DCMAKE_C_COMPILER="${CC_BIN}" -DCMAKE_CXX_COMPILER="${CXX_BIN}"
    -DZENDNNL_BUILD_TYPE="${btype}"
    -DZENDNNL_BUILD_SYS_NPROC="${JOBS}"
    -DZENDNNL_DEPENDS_ONEDNN=ON
    -DZENDNNL_BUILD_GTEST=ON
    -DZENDNNL_BUILD_AI_GTESTS=ON
    -DZENDNNL_BUILD_BENCHDNN=ON
    -DZENDNNL_DEPENDS_PARLOOPER=OFF
    -DZENDNNL_DEPENDS_FBGEMM=OFF
    "${args[@]}"
  )

  foreign="$(for var in "${FOREIGN_VARS[@]}"; do
               [ -n "${!var-}" ] && echo "${var}=${!var}"
             done)"
  # -print-file-name echoes the bare name back when the file is not found.
  libomp="$("${CXX_BIN}" -print-file-name=libomp.so)"
  if [ "${libomp}" = libomp.so ]; then
    libomp="not found"
    note+=" (warning: clang++ ${CC_VER} finds no libomp.so; the OpenMP link may fail)"
  fi
  {
    echo "clang=$(command -v "${CC_BIN}") version=${CC_VER}"
    echo "clang++=$(command -v "${CXX_BIN}") version=$(clang_version "${CXX_BIN}")"
    "${CXX_BIN}" --version | head -n1
    echo "cmake=${CMAKE} $("${CMAKE}" --version | head -n1)"
    echo "ninja=${NINJA} version $("${NINJA}" --version)"
    echo "ld: $(ld --version 2>/dev/null | head -n1)"
    "${CXX_BIN}" -v -x c++ -E /dev/null 2>&1 | grep -m1 'Selected GCC installation'
    echo "libstdc++=$("${CXX_BIN}" -print-file-name=libstdc++.so)"
    echo "libomp=${libomp}"
    echo "commit=$(git rev-parse HEAD 2>/dev/null)"
    echo "tracked_changes=$(git status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
    echo "source_diff=$(source_diff)"
    echo "host=$(hostname) nproc=$(nproc) jobs=${JOBS}"
    echo "PATH:"
    tr ':' '\n' <<< "${PATH}" | sed '/^$/d; s/^/    /'
  } > "${env_log}" 2>&1
  if [ -n "${foreign}" ]; then
    { echo "compiler-affecting environment variables:"; sed 's/^/    /' <<< "${foreign}"; } >> "${env_log}"
    note+=" (warning: $(wc -l <<< "${foreign}") compiler-affecting environment variables set)"
  else
    echo "compiler-affecting environment variables: none" >> "${env_log}"
  fi
  [ -n "${note}" ] && echo "[$(ts)] ${link} ${btype} ${ver}: WARNING${note}"

  if [ "${DRY_RUN}" = 1 ]; then
    echo "    \"${CMAKE}\" -S . -B ${bdir} ${args[*]}"
    echo "    \"${CMAKE}\" --build ${bdir} -j${JOBS}"
    record "${ver}" DRYRUN "${CC_VER}" - - "${env_log}${note}"
    return 0
  fi

  echo "[$(ts)] ${link} ${btype} ${ver}: configuring (log: ${cfg_log})"
  t0=${SECONDS}
  {
    echo "+ \"${CMAKE}\" -S . -B ${bdir} ${args[*]}"
    "${CMAKE}" -S . -B "${bdir}" "${args[@]}"
  } > "${cfg_log}" 2>&1
  rc=$?
  cfg_s="$((SECONDS - t0))s"
  if [ ${rc} -ne 0 ]; then
    record "${ver}" FAIL "${CC_VER}" "${cfg_s}" - "configure rc=${rc}: $(first_error "${cfg_log}")"
    return 1
  fi

  probed="$(sed -n 's/^set(CMAKE_CXX_COMPILER_VERSION "\(.*\)")$/\1/p' \
            "${bdir}"/CMakeFiles/*/CMakeCXXCompiler.cmake 2>/dev/null | head -n1)"
  if [ "${probed}" != "${CC_VER}" ]; then
    record "${ver}" FAIL "${probed:--}" "${cfg_s}" - \
      "cmake found clang++ ${probed:-of unknown version}, expected ${CC_VER}, see ${cfg_log}"
    return 1
  fi

  {
    echo "link=${link}"
    echo "build_type=${btype}"
    echo "compiler=clang-${ver}"
    echo "clang=${CC_VER}"
    echo "cc=$(command -v "${CC_BIN}")"
    echo "cxx=$(command -v "${CXX_BIN}")"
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
    echo "+ \"${CMAKE}\" --build ${bdir} -j${JOBS}"
    "${CMAKE}" --build "${bdir}" -j"${JOBS}"
  } > "${bld_log}" 2>&1
  rc=$?
  if [ ${rc} -ne 0 ]; then
    record "${ver}" FAIL "${CC_VER}" "${cfg_s}" "$((SECONDS - t0))s" \
      "build rc=${rc}: $(first_error "${bld_log}")"
    return 1
  fi
  record "${ver}" PASS "${CC_VER}" "${cfg_s}" "$((SECONDS - t0))s" "${ZENDNN_DIR}/${bdir}${note}"
}

for tool in "${CMAKE}" "${NINJA}"; do
  if [ -z "${tool}" ] || [ ! -x "${tool}" ]; then
    echo "error: cmake or ninja not found or not executable (set CMAKE and NINJA)" >&2
    exit 1
  fi
done
cmake_ver="$("${CMAKE}" --version | sed -n 's/^cmake version \([0-9.]*\).*/\1/p')"
if ! version_ge "${cmake_ver:-0}" 3.26; then
  echo "error: ${CMAKE} is version ${cmake_ver:-unknown}; ZenDNN needs 3.26 or newer (set CMAKE)" >&2
  exit 1
fi

cd "${ZENDNN_DIR}" || exit 1
mkdir -p "${LOG_DIR}" || exit 1

{
  echo "ZenDNN Clang compiler sweep"
  echo "started=$(ts) commit=$(git rev-parse --short HEAD 2>/dev/null) host=$(hostname) dir=${ZENDNN_DIR}"
  echo "links=${LINKS} build_types=${BUILD_TYPE_LIST[*]} compilers=${VERSIONS[*]} jobs=${JOBS} dry_run=${DRY_RUN}"
  echo "cmake=${CMAKE} (${cmake_ver}) ninja=${NINJA}"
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
        record "${ver}" FAIL - - - "ended without a result, see ${LOG_DIR}/clang${ver}_${link}_${btype,,}_env.log"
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
