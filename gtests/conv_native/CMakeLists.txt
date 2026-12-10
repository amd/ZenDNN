# /********************************************************************************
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

# Convolution: conv_direct's API (the configured algorithm, INT8 and BF16 on
# the reference and oneDNN algorithms against an f64 oracle) and the native
# direct convolution. Appended to the parent `gtests` target.
target_sources(gtests
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/conv_test_utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_api.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_native.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_native_families.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_native_tuning.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_quantize_input.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_weight_cache.cpp)
