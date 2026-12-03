#!/bin/bash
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
# Builds the A/B corpus (ab_corpus.cpp) against a ZenDNN worktree and its
# build: the layout's headers come from the source tree (they are not
# installed), the code from the static zendnnl archive and the dependencies
# under <build>/install.  Build one binary per build to compare: each holds
# its build's library.
# Usage: build.sh <worktree> <out-binary> [build dir (default <worktree>/build)]
# env: CXX (c++)
set -euo pipefail
[ "$#" -ge 2 ] && [ "$#" -le 3 ] || { echo "usage: $0 <worktree> <out-binary> [build dir]" >&2; exit 2; }
WT=$(readlink -f "$1")
OUT=$2
B=$(readlink -f "${3:-$WT/build}")
I=$B/install
D=$I/deps
LIB=$B/zendnnl/src/libzendnnl_archive.a
SRC=$(dirname "$(readlink -f "$0")")/ab_corpus.cpp
[ -f "$LIB" ] || { echo "no $LIB: build zendnnl first" >&2; exit 1; }
extra=()
for a in "$D/aoclutils/lib/libaoclutils.a" "$D/aocldlp/lib/libaocl-dlp.a" "$D/onednn/lib/libdnnl.a" \
         "$D/parlooper/lib/libparlooper.a" \
         "$D/libxsmm/lib/libxsmm.a"; do
    [ -f "$a" ] && extra+=("$a")
done
inc=()
for d in "$I/zendnnl/include" "$D/aoclutils/include" "$D/json/include" "$D/aocldlp/include" \
         "$D/onednn/include" "$D/libxsmm/include"; do
    [ -d "$d" ] && inc+=("-I$d")
done
defs=()
native_algo_id=10
if grep -q 'native_brgemm_blocked' "$WT/zendnnl/src/common/op_config.hpp"; then
    defs+=("-DZENDNNL_HAS_NATIVE_BRGEMM_BLOCKED=1")
    native_algo_id=3
fi
"${CXX:-c++}" -std=c++17 -O2 -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 "${defs[@]}" \
    -I"$WT/zendnnl/src" "${inc[@]}" \
    "$SRC" -o "$OUT" "$LIB" -Wl,--push-state,--whole-archive "${extra[@]}" -Wl,--pop-state -ldl -lpthread
printf '%s\n' "$native_algo_id" > "$OUT.native_algo_id"
# A call the native BRGEMM refuses goes back to a default route that differs with AOCL-DLP, and so do some
# verdicts of the corpus: record the build's setting from its generated header (a reconfigured build can keep an
# installed archive it no longer uses), and nothing where the header does not state it. Each configure appends
# its definitions to the header, so the last one is the build's.
rm -f "$OUT.aocl_dlp"
H=$I/zendnnl/include/zendnnl.hpp
aocl_dlp=$( [ -f "$H" ] && awk '$1 == "#define" && $2 == "ZENDNNL_DEPENDS_AOCLDLP" {v = $3} END {print v}' "$H" || true)
case "$aocl_dlp" in
    0|1) printf '%s\n' "$aocl_dlp" > "$OUT.aocl_dlp" ;;
esac
echo "built $OUT from $WT ($(git -C "$WT" rev-parse --short=8 HEAD 2> /dev/null || echo "no git"), \
$(git -C "$WT" status --porcelain --untracked-files=no 2> /dev/null | wc -l) dirty) and $B"
