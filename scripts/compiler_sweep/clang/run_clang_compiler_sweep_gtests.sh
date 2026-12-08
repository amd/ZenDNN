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
# Run the nightly gtest ops across the builds made by run_clang_compiler_sweep.sh,
# one op at a time: the first op runs on every build, then the next op, and so
# on. Every run uses the same seed, so all builds test identical cases.
#
# USAGE:
#
#     scripts/compiler_sweep/clang/run_clang_compiler_sweep_gtests.sh [-t|--build-type TYPE]...
#
#     TYPE is Release, Debug, RelWithDebInfo, MinSizeRel, RelWithAssert or all
#     (case-insensitive); repeat
#     the option or give a comma-separated list.
#
#     scripts/compiler_sweep/clang/run_clang_compiler_sweep_gtests.sh                 # Release builds
#     scripts/compiler_sweep/clang/run_clang_compiler_sweep_gtests.sh -t all          # every build type
#     OPS="matmul conv" scripts/compiler_sweep/clang/run_clang_compiler_sweep_gtests.sh -t debug
#
# CONFIGURATION (all optional; export before running):
#
#     BUILD_TYPES   build types when no --build-type is given, in the same form
#                   (default: Release)
#     VERSIONS      Clang major versions, in order (default: "14 15 16 17 18 19 20 21")
#     LINKS         library types per compiler, in order, space or comma separated
#                   (default: "static shared")
#     BUILDS        explicit build directories (relative to <ZenDNN>), space or
#                   comma separated, overriding VERSIONS, LINKS and the build types
#     OPS           ops to run, in order (default: the nightly op list of
#                   run_nightly_gtests.sh, without batchmatmul)
#     SEED          gtest seed shared by every run (default: chosen once at start)
#     NUM_THREADS   forwarded as --num-threads (default: 24)
#     TEST_NUM      cases per randomized op, forwarded to gtests as --test
#                   (default: the gtests default of 400)
#     TIMEOUT       per-op timeout in seconds, forwarded as --timeout (default:
#                   run_nightly_gtests.sh's own per-op budget)
#     OUT_DIR       output folder (default: <ZenDNN>/compiler_sweep_gtests/<timestamp>)
#     DRY_RUN=1     forward --dry-run: print each gtest command, run nothing
#
# Builds run in compiler order, then build type, then library type:
# build-clang-static-release-16, build-clang-shared-release-16,
# build-clang-static-debug-16, ... Build directories that do not exist are left
# out (and listed in sweep_info.txt), so the default VERSIONS can name
# compilers the host lacks; directories given in BUILDS are always used.
#
# OUTPUT:
#
#     <out>/<op>/gtest_nightly_<label>/   run_nightly_gtests.sh output for one op
#                                         on one build; <label> is
#                                         clang<ver>_<link>_<type>, e.g.
#                                         clang16_static_release
#     <out>/results.tsv                   one row per op and build
#     <out>/matrix.txt                    op x build status table, refreshed after
#                                         each op
#     <out>/sweep_info.txt                seed, threads, builds, ops, commit
#     <out>/console.log                   console output of every
#                                         run_nightly_gtests.sh call
#
# A shared build's gtests finds libzendnnl.so through its RUNPATH
# ($ORIGIN/../zendnnl/lib), and gtests runs with LD_LIBRARY_PATH unset, since it
# would take precedence: a build whose RUNPATH is broken fails here instead of
# passing by accident, and no other installation's libzendnnl.so is tested in
# its place. A build without
# an installed gtests binary is reported as NOBINARY and the sweep continues.
#
# Exit code: 0 if every op passed on every build (or, with DRY_RUN=1, every
# command was printed), 1 otherwise.
# *******************************************************************************

set -u

ZENDNN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
NIGHTLY="${ZENDNN_DIR}/scripts/run_nightly_gtests.sh"
VERSIONS="${VERSIONS:-14 15 16 17 18 19 20 21}"
LINKS="${LINKS:-static shared}"
LINKS="${LINKS//,/ }"
VERSIONS="${VERSIONS//,/ }"
NUM_THREADS="${NUM_THREADS:-24}"
TEST_NUM="${TEST_NUM:-}"
SEED="${SEED:-$(date +%s)}"
TIMEOUT="${TIMEOUT:-}"
DRY_RUN="${DRY_RUN:-0}"
OUT_DIR="${OUT_DIR:-${ZENDNN_DIR}/compiler_sweep_gtests/$(date +%Y%m%d_%H%M%S)}"
RESULTS="${OUT_DIR}/results.tsv"
MATRIX="${OUT_DIR}/matrix.txt"
CONSOLE="${OUT_DIR}/console.log"
ALL_BUILD_TYPES=(Release Debug RelWithDebInfo MinSizeRel RelWithAssert)

ts() { date '+%Y-%m-%d %H:%M:%S'; }

usage() {
  cat <<EOF
usage: $(basename "$0") [-t|--build-type TYPE]...

  -t, --build-type TYPE  Release, Debug, RelWithDebInfo, MinSizeRel, RelWithAssert
                         or all (case-insensitive); repeat or comma-separate (default: \$BUILD_TYPES or Release)
  -h, --help             show this help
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

# build-clang-static-debug-16 -> clang16_static_debug; any other name is sanitized.
label_of() {
  if [[ "$1" =~ ^build-clang-(static|shared)-(release|debug|relwithdebinfo|minsizerel|relwithassert)-([0-9]+)$ ]]; then
    echo "clang${BASH_REMATCH[3]}_${BASH_REMATCH[1]}_${BASH_REMATCH[2]}"
  else
    local l="${1#build-}"
    echo "${l//[^A-Za-z0-9_]/_}"
  fi
}

write_matrix() {
  awk -F'\t' -v labels="${LABELS[*]}" '
    NR == 1 { next }
    {
      st[$1 SUBSEP $2] = $3
      if (!($1 in seen)) { seen[$1] = 1; ops[++n] = $1 }
    }
    END {
      nb = split(labels, b, " ")
      w = 8
      for (i = 1; i <= nb; i++) if (length(b[i]) > w) w = length(b[i])
      printf "%-22s", "op"
      for (i = 1; i <= nb; i++) printf " %-*s", w, b[i]
      printf "\n"
      for (j = 1; j <= n; j++) {
        printf "%-22s", ops[j]
        for (i = 1; i <= nb; i++) {
          k = ops[j] SUBSEP b[i]
          printf " %-*s", w, (k in st) ? st[k] : "-"
        }
        printf "\n"
      }
    }' "${RESULTS}" > "${MATRIX}"
}

build_types_arg=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -t|--build-type)
      [ "$#" -ge 2 ] || { echo "error: $1 needs a value" >&2; usage >&2; exit 1; }
      build_types_arg+=" $2"; shift 2 ;;
    --build-type=*) build_types_arg+=" ${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 1 ;;
  esac
done
parse_build_types "${build_types_arg:-${BUILD_TYPES:-Release}}" || exit 1

ABSENT=()
if [ -n "${BUILDS:-}" ]; then
  read -r -a BUILD_DIRS <<< "${BUILDS//,/ }"
else
  BUILD_DIRS=()
  for ver in ${VERSIONS}; do
    for btype in "${BUILD_TYPE_LIST[@]}"; do
      for link in ${LINKS}; do
        bdir="build-clang-${link}-${btype,,}-${ver}"
        if [ -d "${ZENDNN_DIR}/${bdir}" ]; then
          BUILD_DIRS+=("${bdir}")
        else
          ABSENT+=("${bdir}")
        fi
      done
    done
  done
fi
LABELS=()
for bdir in "${BUILD_DIRS[@]}"; do
  LABELS+=("$(label_of "${bdir}")")
done

if [ -n "${OPS:-}" ]; then
  read -r -a OP_LIST <<< "${OPS//,/ }"
else
  mapfile -t OP_LIST < <(sed -n '/^OP_NAMES=(/,/^)/{/^  [a-z0-9_]*$/p}' "${NIGHTLY}" \
                           | tr -d ' \r' | grep -vx batchmatmul)
fi
if [ "${#OP_LIST[@]}" -eq 0 ] || [ "${#BUILD_DIRS[@]}" -eq 0 ]; then
  echo "error: no ops or no builds selected (no build-clang-* directories found?)" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}" || exit 1
printf 'op\tbuild\tstatus\tpassed\tfailed\tskipped\tduration_s\trc\tlog\n' > "${RESULTS}"
{
  echo "ZenDNN Clang compiler sweep: gtests"
  echo "started=$(ts) commit=$(git -C "${ZENDNN_DIR}" rev-parse --short HEAD 2>/dev/null) host=$(hostname)"
  echo "seed=${SEED} num_threads=${NUM_THREADS} test_num=${TEST_NUM:-gtests default} timeout=${TIMEOUT:-nightly default} dry_run=${DRY_RUN}"
  [ -z "${BUILDS:-}" ] && echo "build_types=${BUILD_TYPE_LIST[*]}"
  echo "builds=${BUILD_DIRS[*]}"
  [ "${#ABSENT[@]}" -gt 0 ] && echo "absent=${ABSENT[*]}"
  echo "ops=${OP_LIST[*]}"
} > "${OUT_DIR}/sweep_info.txt"
cat "${OUT_DIR}/sweep_info.txt"
echo "output: ${OUT_DIR}"

failed=0
for op in "${OP_LIST[@]}"; do
  for i in "${!BUILD_DIRS[@]}"; do
    bdir="${BUILD_DIRS[$i]}"
    label="${LABELS[$i]}"
    bin="${ZENDNN_DIR}/${bdir}/install/gtests/gtests"
    run_dir="${OUT_DIR}/${op}/gtest_nightly_${label}"

    if [ ! -x "${bin}" ]; then
      printf '%s\t%s\tNOBINARY\t0\t0\t0\t0\t-\t%s\n' "${op}" "${label}" "${bin}" >> "${RESULTS}"
      echo "[$(ts)] ${op} on ${label}: NOBINARY (${bin})"
      failed=1
      continue
    fi

    args=(--binary "${bin}" --num-threads "${NUM_THREADS}" --seed "${SEED}"
          --ops "${op}" --output-dir "${OUT_DIR}/${op}" --date "${label}")
    [ -n "${TEST_NUM}" ] && args+=(--extra --test --extra "${TEST_NUM}")
    [ -n "${TIMEOUT}" ] && args+=(--timeout "${TIMEOUT}")
    [ "${DRY_RUN}" = 1 ] && args+=(--dry-run)

    mkdir -p "${OUT_DIR}/${op}"
    echo "[$(ts)] ${op} on ${label}: running"
    {
      echo "===== $(ts) ${op} on ${label}"
      env -u LD_LIBRARY_PATH bash "${NIGHTLY}" "${args[@]}"
    } >> "${CONSOLE}" 2>&1
    rc=$?

    row="$(sed -n 2p "${run_dir}/summary.tsv" 2>/dev/null | tr -d '\r')"
    if [ -n "${row}" ]; then
      IFS=$'\t' read -r _ status passed nfail skipped dur op_rc _ _ logf <<< "${row}"
      log="${run_dir}/${logf}"
    else
      passed=0 nfail=0 skipped=0 dur=0 op_rc="${rc}" log="${CONSOLE}"
      if [ "${DRY_RUN}" = 1 ] && [ "${rc}" -eq 0 ]; then
        status=DRYRUN
      else
        status=ERROR
      fi
    fi
    # run_nightly_gtests.sh exits on a bad argument before it truncates
    # summary.tsv, so a reused OUT_DIR can still hold an earlier run's row.
    if [ "${rc}" -ne 0 ] && [[ "${status}" = PASS || "${status}" = DRYRUN ]]; then
      status=ERROR
      passed=0 nfail=0 skipped=0 dur=0 op_rc="${rc}" log="${CONSOLE}"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${op}" "${label}" "${status}" \
      "${passed}" "${nfail}" "${skipped}" "${dur}" "${op_rc}" "${log}" >> "${RESULTS}"
    case "${status}" in PASS|DRYRUN) ;; *) failed=1 ;; esac
    echo "[$(ts)] ${op} on ${label}: ${status} passed=${passed} failed=${nfail} skipped=${skipped} duration=${dur}s"
  done
  write_matrix
done

echo "finished=$(ts) result=$([ ${failed} -eq 0 ] && echo PASS || echo FAIL)" \
  >> "${OUT_DIR}/sweep_info.txt"
echo
cat "${MATRIX}" 2>/dev/null
exit ${failed}
