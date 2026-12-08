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
include_guard(GLOBAL)

# Include after project(): the flags are derived from the Release ones, which
# CMake sets only when the languages are enabled.
set(ZENDNNL_BUILD_TYPES Release Debug RelWithDebInfo MinSizeRel RelWithAssert)

# RelWithAssert is not a CMake build type, so CMake gives it no flags. Without
# these definitions it would silently build unoptimized. It is Release with
# NDEBUG left undefined, so assert() and debug-only code such as LOG_DEBUG_INFO
# are compiled in; it is not meant for performance measurements.
#
# When CMAKE_BUILD_TYPE is RelWithAssert, CMake has already cached these
# variables as empty, so fill them when empty and keep a user-set value.
foreach(_lang C CXX)
  if(NOT CMAKE_${_lang}_FLAGS_RELWITHASSERT)
    string(REGEX REPLACE "(^| )[-/]DNDEBUG( |$)" " "
      _zendnnl_flags "${CMAKE_${_lang}_FLAGS_RELEASE}")
    string(STRIP "${_zendnnl_flags}" _zendnnl_flags)
    set(CMAKE_${_lang}_FLAGS_RELWITHASSERT "${_zendnnl_flags}" CACHE STRING
      "Flags used by the ${_lang} compiler during RelWithAssert builds." FORCE)
  endif()
  mark_as_advanced(CMAKE_${_lang}_FLAGS_RELWITHASSERT)
endforeach()

foreach(_kind EXE SHARED MODULE STATIC)
  if(NOT CMAKE_${_kind}_LINKER_FLAGS_RELWITHASSERT)
    set(CMAKE_${_kind}_LINKER_FLAGS_RELWITHASSERT
      "${CMAKE_${_kind}_LINKER_FLAGS_RELEASE}" CACHE STRING
      "Flags used by the ${_kind} linker during RelWithAssert builds." FORCE)
  endif()
  mark_as_advanced(CMAKE_${_kind}_LINKER_FLAGS_RELWITHASSERT)
endforeach()

get_property(_zendnnl_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_zendnnl_multi_config AND
   NOT "RelWithAssert" IN_LIST CMAKE_CONFIGURATION_TYPES)
  list(APPEND CMAKE_CONFIGURATION_TYPES RelWithAssert)
  set(CMAKE_CONFIGURATION_TYPES "${CMAKE_CONFIGURATION_TYPES}" CACHE STRING
    "Configurations available to multi-config generators." FORCE)
endif()
