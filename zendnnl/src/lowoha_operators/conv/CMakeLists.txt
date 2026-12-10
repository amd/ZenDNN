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

set(lowoha_conv_sources
  lowoha_conv.cpp
  lowoha_conv_utils.cpp
  onednn_kernel.cpp
  reference_kernel.cpp
  conv_native/native_conv.cpp
  conv_native/common/conv_native_epilogue.cpp
  conv_native/common/conv_native_inplace.cpp
  conv_native/common/conv_native_pack.cpp
  conv_native/kernel/conv_native_kernels.cpp
  conv_native/looper/conv_native_looper.cpp
  conv_native/planner/conv_native_planner.cpp)

set(lowoha_conv_public_headers
  lowoha_conv.hpp
  lowoha_conv_common.hpp
  lowoha_conv_utils.hpp)

set(lowoha_conv_private_headers
  onednn_kernel.hpp
  conv_cache_key.hpp
  reference_kernel.hpp
  conv_native/native_conv.hpp
  conv_native/conv_native_call.hpp
  conv_native/common/conv_native_epilogue.hpp
  conv_native/common/conv_native_families.hpp
  conv_native/common/conv_native_format.hpp
  conv_native/common/conv_native_fused.hpp
  conv_native/common/conv_native_inplace.hpp
  conv_native/common/conv_native_pack.hpp
  conv_native/families/bf16/bf16_call.hpp
  conv_native/families/bf16/bf16_exec.hpp
  conv_native/families/bf16/bf16_plan.hpp
  conv_native/families/int8/int8_call.hpp
  conv_native/families/int8/int8_exec.hpp
  conv_native/families/int8/int8_plan.hpp
  conv_native/kernel/conv_native_kernels.hpp
  conv_native/kernel/conv_native_registry.hpp
  conv_native/looper/conv_native_looper.hpp
  conv_native/looper/conv_native_run.hpp
  conv_native/looper/conv_native_session.hpp
  conv_native/planner/conv_native_family_plan.hpp
  conv_native/planner/conv_native_planner.hpp)

if(ZENDNNL_LIB_BUILD_ARCHIVE)
  target_sources(zendnnl_archive
    PRIVATE ${lowoha_conv_sources}
    PUBLIC  FILE_SET zendnnl_headers
            TYPE HEADERS FILES ${lowoha_conv_public_headers}
    PRIVATE FILE_SET zendnnl_pvt_headers
            TYPE HEADERS FILES ${lowoha_conv_private_headers})
endif()

if(ZENDNNL_LIB_BUILD_SHARED)
  target_sources(zendnnl
    PRIVATE ${lowoha_conv_sources}
    PUBLIC  FILE_SET zendnnl_headers
            TYPE HEADERS FILES ${lowoha_conv_public_headers}
    PRIVATE FILE_SET zendnnl_pvt_headers
            TYPE HEADERS FILES ${lowoha_conv_private_headers})
endif()

# append header files to top level include file
set(inc_subdir ${CMAKE_CURRENT_SOURCE_DIR})
cmake_path(RELATIVE_PATH inc_subdir
  BASE_DIRECTORY ${CMAKE_SOURCE_DIR}/src)

list(APPEND lowoha_conv_public_headers_list
  ${lowoha_conv_public_headers})
create_header_file(${zendnnl_inc_file}
  ${inc_subdir}
  "${lowoha_conv_public_headers_list}")
