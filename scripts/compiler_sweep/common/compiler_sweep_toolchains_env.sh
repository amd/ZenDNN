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
# Put the compilers from install_compiler_sweep_toolchains.sh (next to this
# file) first on PATH, so the GCC and Clang compiler sweeps find them. Source it
# from bash:
#
#     source scripts/compiler_sweep/common/compiler_sweep_toolchains_env.sh
#
# SWEEP_TOOLCHAINS_DIR is the install folder, as for the install script
# (default: ${HOME}/zendnnl_compiler_sweep_toolchains).
# *******************************************************************************

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  echo "error: source this file instead of running it" >&2
  exit 1
fi

export SWEEP_TOOLCHAINS_DIR="${SWEEP_TOOLCHAINS_DIR:-${HOME}/zendnnl_compiler_sweep_toolchains}"
if [ -d "${SWEEP_TOOLCHAINS_DIR}/bin" ]; then
  # Move the folder to the front even if PATH already has it further back.
  _sweep_path=":${PATH}:"
  while [[ "${_sweep_path}" == *":${SWEEP_TOOLCHAINS_DIR}/bin:"* ]]; do
    _sweep_path="${_sweep_path//":${SWEEP_TOOLCHAINS_DIR}/bin:"/:}"
  done
  _sweep_path="${_sweep_path#:}"
  _sweep_path="${_sweep_path%:}"
  export PATH="${SWEEP_TOOLCHAINS_DIR}/bin${_sweep_path:+:${_sweep_path}}"
  unset _sweep_path
else
  echo "warning: ${SWEEP_TOOLCHAINS_DIR}/bin not found; run scripts/compiler_sweep/common/install_compiler_sweep_toolchains.sh" >&2
fi
