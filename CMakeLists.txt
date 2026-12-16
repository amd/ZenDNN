# *******************************************************************************
# * Copyright (c) 2023-2024 Advanced Micro Devices, Inc. All rights reserved.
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

cmake_minimum_required(VERSION 3.26)

# project information
project(ZENDNNL VERSION 6.2.0
  DESCRIPTION "Accelerated Deep Learning Inference on AMD Zen Architecture"
  LANGUAGES C CXX)

# pre-release suffix appended to the numeric project version; project() only
# accepts numeric MAJOR.MINOR.PATCH components, so it is added after project()
set(ZENDNNL_VERSION_SUFFIX "-dev")

# specify c++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# C and C++ Compiler Information
message(STATUS "${ZENDNNL_MSG_PREFIX}C_COMPILER_ID=${CMAKE_C_COMPILER_ID}")
message(STATUS "${ZENDNNL_MSG_PREFIX}C_COMPILER_VERSION=${CMAKE_C_COMPILER_VERSION}")
message(STATUS "${ZENDNNL_MSG_PREFIX}C_COMPILER_PATH=${CMAKE_C_COMPILER}")
message(STATUS "${ZENDNNL_MSG_PREFIX}CXX_COMPILER_ID=${CMAKE_CXX_COMPILER_ID}")
message(STATUS "${ZENDNNL_MSG_PREFIX}CXX_COMPILER_VERSION=${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "${ZENDNNL_MSG_PREFIX}CXX_COMPILER_PATH=${CMAKE_CXX_COMPILER}")

# On Windows, ZenDNN builds only with MSVC (cl). MSVC is also set for
# clang-cl, so test the compiler ID.
if(WIN32 AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  message(FATAL_ERROR
    "${ZENDNNL_MSG_PREFIX}On Windows, ZenDNN requires MSVC >= 19.43 "
    "(Visual Studio 2022 17.13); other compilers, such as clang-cl or "
    "MinGW, are not supported. Found ${CMAKE_CXX_COMPILER_ID} "
    "${CMAKE_CXX_COMPILER_VERSION}.")
endif()

# minimum msvc version
if(MSVC AND MSVC_VERSION LESS 1943)
  message(FATAL_ERROR
    "${ZENDNNL_MSG_PREFIX}MSVC >= 19.43 (Visual Studio 2022 17.13) is "
    "required. Found ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} "
    "(MSVC toolset ${MSVC_VERSION}).")
endif()

# project version
set(ZENDNNL_PROJECT_VERSION ${PROJECT_VERSION}${ZENDNNL_VERSION_SUFFIX})

# zendnnl module path
set(ZENDNNL_MODULE_PATH "${ZENDNNL_SOURCE_DIR}/cmake"
  CACHE PATH "zendnnl module path" FORCE)
set(CMAKE_MODULE_PATH "${ZENDNNL_MODULE_PATH}")

# cmake modules
include(ExternalProject)
include(CMakeDependentOption)

# zendnnl modules
include(ZenDnnlMacros)
include(ZenDnnlOptions)
include(ZenDnnlDependenciesInfo)

# build system information
if(NOT DEFINED ZENDNNL_BUILD_SYS_NPROC)
  cmake_host_system_information(RESULT ZENDNNL_BUILD_SYS_NPROC QUERY NUMBER_OF_PHYSICAL_CORES)
endif()

# openmp support
find_package(OpenMP REQUIRED QUIET)

# ZENDNNL version information
message(STATUS "${ZENDNNL_MSG_PREFIX}ZENDNNL_PROJECT_VERSION=${ZENDNNL_PROJECT_VERSION}")

# build dependencies
include(BuildDependencies)

# build zendnnl library
include(ExternProjZENDNNL)
include(ExternProjZenDnnlExamples)
include(ExternProjZenDnnlBenchDNN)

# build doxygen docs
add_subdirectory(docs/doxygen)
