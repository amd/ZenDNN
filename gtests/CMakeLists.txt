# ********************************************************************************
# * Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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

if(ZENDNNL_BUILD_GTEST)
  # find gtest
  set(GTEST_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/deps/gtest")
  set(GTest_ROOT "${GTEST_INSTALL_DIR}")
  set(GTest_DIR "${GTest_ROOT}/lib/cmake/GTest")
  find_package(GTest REQUIRED)
  if(GTest_FOUND)
    message(STATUS "GTest forund at ${GTest_ROOT}")
  endif()

  message(DEBUG "building gtests...")

  set(gtests_sources
    gtest_main.cpp
    gtest_utils.cpp
    test_matmul.cpp
    test_lru_cache.cpp
    test_data_types.cpp
    test_batchmatmul.cpp
    test_embag.cpp
    test_embedding.cpp
    test_normalization.cpp
    test_hstu_attention.cpp
    test_hstu_attention_int8.cpp
    test_gated_layer_norm.cpp
    test_gdn.cpp
    test_gdn_ck_gemm.cpp
    test_sdpa.cpp
    test_sdpa_ck_gemm.cpp
    test_sdpa_ck_int8.cpp
    test_omp_api.cpp
    test_quant_layout.cpp
    test_quant_defaults.cpp
    test_softmax.cpp)

  # test_postop_cache.cpp exercises the AOCL-DLP post-op metadata cache
  # (create_dlp_post_op / clear_aocl_postop_metadata_cache), and
  # test_weight_cache_inplace.cpp drives the AOCL-DLP blocked INT8 matmul
  # (aocl_dlp_blocked); both only work when AOCL-DLP is built in. Without it
  # matmul_direct rejects aocl_dlp_blocked (status_t::unimplemented).
  if(ZENDNNL_DEPENDS_AOCLDLP)
    list(APPEND gtests_sources test_postop_cache.cpp)
    list(APPEND gtests_sources test_weight_cache_inplace.cpp)
    list(APPEND gtests_sources test_static_quant_prepack.cpp)
    list(APPEND gtests_sources test_matmul_aocl_dlp.cpp)
  endif()
  if(ZENDNNL_DEPENDS_ONEDNN)
    list(APPEND gtests_sources test_onednn_weight_cache_inplace.cpp)
  endif()
  # Group-matmul-specific gtest artifacts (5 test files + 2 helper TUs +
  # moe_test_utils.hpp + README) live in the `group_matmul/` subdirectory.
  # Reorder gtest artifacts (5 behavior-focused test files + shared
  # reorder_test_common.hpp) live in the `reorder/` subdirectory.
  # Both are sourced via `add_subdirectory()` below after the gtests target
  # exists.

  set(gtests_headers
    gtest_utils.hpp)

  # Add AI gtests if enabled
  if(ZENDNNL_BUILD_AI_GTESTS)
    message(STATUS "Including AI gtests...")
    list(APPEND gtests_sources
      ai_gtests/gtest_utils_ai.cpp
      ai_gtests/test_matmul_ai.cpp
      ai_gtests/gtest_utils_batchmatmul_ai.cpp
      ai_gtests/test_batchmatmul_ai.cpp
      ai_gtests/gtest_utils_embag_ai.cpp
      ai_gtests/test_embag_ai.cpp
      ai_gtests/gemv/gtest_utils_gemv_ai.cpp
      ai_gtests/gemv/test_gemv_ai.cpp)
    list(APPEND gtests_headers
      ai_gtests/gtest_utils_ai.hpp
      ai_gtests/gtest_utils_batchmatmul_ai.hpp
      ai_gtests/gtest_utils_embag_ai.hpp
      ai_gtests/gemv/gtest_utils_gemv_ai.hpp)
  else()
    message(STATUS "AI gtests disabled...")
  endif()

  add_executable(gtests ${gtests_sources})
  # Adds group_matmul/ test sources to the gtests target via
  # target_sources().  Must come AFTER add_executable so the target
  # exists.
  add_subdirectory(group_matmul)
  # Adds group_embag/ test sources to the gtests target.
  add_subdirectory(group_embag)
  # Adds reorder/ test sources to the gtests target.
  add_subdirectory(reorder)
  # Adds matmul_native/ test sources to the gtests target.
  add_subdirectory(matmul_native)
  # Adds conv_native/ test sources to the gtests target.
  add_subdirectory(conv_native)
  # Adds pooling_native/ test sources to the gtests target.
  add_subdirectory(pooling_native)

  target_include_directories(gtests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../zendnnl/src"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/group_matmul"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/group_embag"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/reorder")

  # Link to OpenMP and GTest
  target_link_libraries(gtests
    PRIVATE OpenMP::OpenMP_CXX
    PRIVATE GTest::gtest
    PRIVATE GTest::gtest_main)

  # Link to whichever zendnnl library variant was built
  if(TARGET zendnnl_archive)
    # Prefer static library if available
    target_link_libraries(gtests PRIVATE zendnnl_archive)
    message(STATUS "Gtests linking to static library (zendnnl_archive)")
  elseif(TARGET zendnnl)
    # Fall back to shared library
    target_link_libraries(gtests PRIVATE zendnnl)
    message(STATUS "Gtests linking to shared library (zendnnl)")
    # When linking the shared libzendnnl.so, the installed gtests binary
    # (install/gtests/gtests) must be able to locate the library at runtime.
    # libzendnnl.so is installed to install/zendnnl/lib, so embed an $ORIGIN-
    # relative RUNPATH instead of relying on LD_LIBRARY_PATH.
    set_target_properties(gtests PROPERTIES
      INSTALL_RPATH "$ORIGIN/../zendnnl/lib")
    if(WIN32 AND ZENDNNL_DEPENDS_AOCLDLP)
      # Tests call AOCL-DLP directly, which zendnnl.dll does not export, and
      # it registers its kernels in static initializers, so link all of it.
      target_link_libraries(gtests PRIVATE
        "$<LINK_LIBRARY:WHOLE_ARCHIVE,aocldlp::aocl_dlp_static>")
      set(gtests_aocldlp_linked ON)
    endif()
  else()
    message(FATAL_ERROR "No zendnnl library target found for gtests!")
  endif()

  # In framework builds, the archive uses COMPILE_ONLY so consumers must
  # link dependencies explicitly. In standalone builds the archive is
  # self-contained via WHOLE_ARCHIVE — no extra link needed.
  if(ZENDNNL_FWK_BUILD)
    # CMake rejects a plain link next to the whole-archive one above.
    if(ZENDNNL_DEPENDS_AOCLDLP AND TARGET aocldlp::aocl_dlp_static
       AND NOT gtests_aocldlp_linked)
      target_link_libraries(gtests PRIVATE aocldlp::aocl_dlp_static)
    endif()
    if(ZENDNNL_DEPENDS_ONEDNN AND TARGET DNNL::dnnl)
      target_link_libraries(gtests PRIVATE DNNL::dnnl)
    endif()
    if(ZENDNNL_DEPENDS_PARLOOPER AND TARGET parlooper::parlooper_archive)
      target_link_libraries(gtests PRIVATE parlooper::parlooper_archive)
    endif()
    if(ZENDNNL_DEPENDS_FBGEMM AND TARGET fbgemm::fbgemm_archive)
      target_link_libraries(gtests PRIVATE fbgemm::fbgemm_archive)
    endif()
  endif()

  # if (ZENDNNL_DEPENDS_AOCLDLP)
  #   target_link_libraries(gtests aocldlp::aocl_dlp_static)
  # endif()

  if(ZENDNNL_CODE_COVERAGE)
    message(STATUS "code-coverage enabled for zendnnl gtests")
    target_compile_options(gtests PRIVATE --coverage -O0 -g)
    target_link_options(gtests PRIVATE --coverage)
  endif()

  if(ZENDNNL_BUILD_ASAN AND CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "ASAN enabled for zendnnl gtests")
    set(SANITIZER_FLAGS -fsanitize=address -fno-omit-frame-pointer -O1)
    target_compile_options(gtests PRIVATE ${SANITIZER_FLAGS})
    target_link_options(gtests PRIVATE "-fsanitize=address")
  endif()

  install(TARGETS gtests
    DESTINATION gtests)
else()
  message(STATUS "gtests build is disabled...")
endif()
