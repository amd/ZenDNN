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

# Weight formats of the native BRGEMM: a module per format (its descriptor,
# its decode and the routes of its weight type besides the native BRGEMM),
# gathered by the registries, and a module per GGML format over its storage
# format, gathered by the GGML registry
set(sources
  native_int8_source_route.cpp
  bf16/bf16_route.cpp
  f16/f16_route.cpp
  f32/f32_route.cpp
  s4/s4_route.cpp
  s8/s8_route.cpp)

set(headers
  native_decodes.hpp
  native_formats.hpp
  native_int8_source_route.hpp
  native_weight_routes.hpp
  bf16/bf16_format.hpp
  bf16/bf16_route.hpp
  f16/f16_format.hpp
  f16/f16_route.hpp
  f32/f32_format.hpp
  f32/f32_route.hpp
  ggml/native_ggml_formats.hpp
  ggml/q4_0/q4_0_format.hpp
  ggml/q4_k/q4_k_format.hpp
  ggml/q8_0/q8_0_format.hpp
  s4/s4_decode.hpp
  s4/s4_format.hpp
  s4/s4_route.hpp
  s8/s8_decode.hpp
  s8/s8_format.hpp
  s8/s8_route.hpp)

if(ZENDNNL_LIB_BUILD_ARCHIVE)
  target_sources(zendnnl_archive
    PRIVATE ${sources}
    PRIVATE FILE_SET zendnnl_pvt_headers
            TYPE HEADERS FILES ${headers})
endif()

if(ZENDNNL_LIB_BUILD_SHARED)
  target_sources(zendnnl
    PRIVATE ${sources}
    PRIVATE FILE_SET zendnnl_pvt_headers
            TYPE HEADERS FILES ${headers})
endif()
