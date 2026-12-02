# *******************************************************************************
# * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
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

include(ZenDnnlOptions)

if(ZENDNNL_DEPENDS_AOCLDLP)

  message(DEBUG "${ZENDNNL_MSG_PREFIX}Configuring AOCL-DLP...")

  if (NOT ZENDNNL_AOCLDLP_INJECTED)
    list(APPEND AD_CMAKE_ARGS "-DDLP_THREADING_MODEL=openmp")
    list(APPEND AD_CMAKE_ARGS "-DCMAKE_BUILD_TYPE=Release")
    list(APPEND AD_CMAKE_ARGS "-DCMAKE_VERBOSE_MAKEFILE=OFF")
    list(APPEND AD_CMAKE_ARGS "-DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>")

    list(APPEND AD_CMAKE_ARGS "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}")
    list(APPEND AD_CMAKE_ARGS "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
    # Match the C runtime of a Debug ZenDNNL build on Windows.
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _ad_build_type)
    if(WIN32 AND _ad_build_type STREQUAL "DEBUG")
      list(APPEND AD_CMAKE_ARGS "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDebugDLL")
    endif()

    # uncoment if openmp root need to be given
    # list(APPEND AD_CMAKE_ARGS "-DDLP_OPENMP_ROOT=/path/to/openmp")

    # -------------------------------------------------------------------------
    # Workaround: Rename AOCL-DLP's Xbyak namespace to avoid ODR conflicts
    # with other third party Xbyak. Without this flag, the linker silently picks one
    # version's weak symbols for both libraries, causing SIGILL (illegal
    # instruction) on FP16 paths or crashes on F32/BF16 depending on link order.
    # The -DXbyak=XbyakAOCL flag renames the namespace at the preprocessor level
    # so both libraries compile to uniquely-named symbols with zero overhead.
    # -------------------------------------------------------------------------
    # Strip -Werror from flags before passing to third-party AOCL-DLP to prevent
    # parent build's zero-warning policy from breaking dependency code we don't control.
    set(AD_C_FLAGS "${CMAKE_C_FLAGS}")
    set(AD_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REGEX REPLACE "(^| )-Werror(=[^ ]*)?( |$)" "\\1\\3" AD_C_FLAGS "${AD_C_FLAGS}")
    string(REGEX REPLACE "(^| )-Werror(=[^ ]*)?( |$)" "\\1\\3" AD_CXX_FLAGS "${AD_CXX_FLAGS}")
    string(REGEX REPLACE "(^| )/WX( |$)" "\\1\\2" AD_C_FLAGS "${AD_C_FLAGS}")
    string(REGEX REPLACE "(^| )/WX( |$)" "\\1\\2" AD_CXX_FLAGS "${AD_CXX_FLAGS}")
    list(APPEND AD_CMAKE_ARGS "-DCMAKE_C_FLAGS=${AD_C_FLAGS}")
    list(APPEND AD_CMAKE_ARGS "-DCMAKE_CXX_FLAGS=${AD_CXX_FLAGS} -DXbyak=XbyakAOCL")

    message(DEBUG "${ZENDNNL_MSG_PREFIX}AOCLDLP_CMAKE_ARGS=${AD_CMAKE_ARGS}")

    set(NPROC ${ZENDNNL_BUILD_SYS_NPROC})
    # MSBuild rejects "-j" and has no "all" target.
    if(CMAKE_GENERATOR MATCHES "^Visual Studio")
      set(AD_BUILD_COMMAND cmake --build . --config Release --parallel ${NPROC})
    else()
      set(AD_BUILD_COMMAND cmake --build . --config Release --target all -- -j${NPROC})
    endif()

    # AOCL-DLP's static library keeps its classic API dllexport, so any DLL
    # linking ZenDNNL would re-export it. On Windows, strip that, skip
    # AOCL-DLP's DLL, which ZenDNNL does not use, and make AOCL-DLP's package
    # config offer only the static library.
    set(AD_PATCH_ARGS "")
    if(WIN32)
      set(AD_PATCH_ARGS PATCH_COMMAND ${CMAKE_COMMAND} -DDEPENDENCY=aocldlp
        -DSOURCE_DIR=<SOURCE_DIR> -P "${CMAKE_CURRENT_LIST_DIR}/StripAoclDllExport.cmake")
    endif()
    if (ZENDNNL_LOCAL_AOCLDLP)
      message(WARNING "${ZENDNNL_MSG_PREFIX}AOCL-DLP will be built from local source at ${AOCLDLP_ROOT_DIR}. This version may not be fully compatible with ZenDNN. If unsure, it is recommended to use the standard ZenDNN build.")
      message(DEBUG "${ZENDNNL_MSG_PREFIX}Will use local AOCL-DLP from ${AOCLDLP_ROOT_DIR}")

      set(AOCLDLP_DEPS_LINK "${ZENDNNL_DEPS_DIR}/aocldlp")
      if(NOT "${AOCLDLP_ROOT_DIR}" STREQUAL "${AOCLDLP_DEPS_LINK}")
        if(EXISTS "${AOCLDLP_DEPS_LINK}")
          if(IS_SYMLINK "${AOCLDLP_DEPS_LINK}")
            file(REMOVE "${AOCLDLP_DEPS_LINK}")
          else()
            message(WARNING "${ZENDNNL_MSG_PREFIX}${AOCLDLP_DEPS_LINK} exists and is not a symlink. Skipping symlink creation. Remove it manually if needed.")
          endif()
        endif()
        if(NOT EXISTS "${AOCLDLP_DEPS_LINK}")
          execute_process(COMMAND ${CMAKE_COMMAND} -E create_symlink
            "${AOCLDLP_ROOT_DIR}" "${AOCLDLP_DEPS_LINK}")
          message(STATUS "${ZENDNNL_MSG_PREFIX}Created symlink ${AOCLDLP_DEPS_LINK} -> ${AOCLDLP_ROOT_DIR}")
        endif()
      endif()

      ExternalProject_ADD(zendnnl-deps-aocldlp
        SOURCE_DIR "${AOCLDLP_ROOT_DIR}"
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/aocldlp"
        INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/deps/aocldlp"
        ${AD_PATCH_ARGS}
        CMAKE_ARGS ${AD_CMAKE_ARGS}
        BUILD_COMMAND ${AD_BUILD_COMMAND}
        INSTALL_COMMAND cmake --build . --config Release --target install)
    else()
      message(DEBUG "${ZENDNNL_MSG_PREFIX}Will download AOCL-DLP with tag ${AOCLDLP_GIT_TAG}")
      ExternalProject_ADD(zendnnl-deps-aocldlp
        SOURCE_DIR "${AOCLDLP_ROOT_DIR}"
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/aocldlp"
        INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/deps/aocldlp"
        GIT_REPOSITORY ${AOCLDLP_GIT_REPO}
        GIT_TAG ${AOCLDLP_GIT_TAG}
        GIT_PROGRESS ${AOCLDLP_GIT_PROGRESS}
        ${AD_PATCH_ARGS}
        CMAKE_ARGS ${AD_CMAKE_ARGS}
        BUILD_COMMAND ${AD_BUILD_COMMAND}
        INSTALL_COMMAND cmake --build . --config Release --target install
        UPDATE_DISCONNECTED TRUE)
    endif()

    list(APPEND AOCLDLP_CLEAN_FILES "${CMAKE_CURRENT_BINARY_DIR}/aocldlp")
    list(APPEND AOCLDLP_CLEAN_FILES "${CMAKE_INSTALL_PREFIX}/deps/aocldlp")

    set_target_properties(zendnnl-deps-aocldlp
      PROPERTIES
      ADDITIONAL_CLEAN_FILES "${AOCLDLP_CLEAN_FILES}")
  else()
    message(WARNING "${ZENDNNL_MSG_PREFIX}AOCL-DLP will be injected from ${ZENDNNL_AOCLDLP_INJECT_DIR}. This version may not be fully compatible with ZenDNN. If unsure, it is recommended to use the standard ZenDNN build.")
    #add a custom target that create a soft link
    set(SYMLNK_DST "${CMAKE_INSTALL_PREFIX}/deps/aocldlp")
    set(SYMLNK_SRC "${ZENDNNL_AOCLDLP_INJECT_DIR}")

    # blocked for consistency with onednn
    # if (EXISTS ${SYMLNK_DST})
    #   file(REMOVE_RECURSE ${SYMLNK_DST})
    # endif()

    message(DEBUG
      "${ZENDNNL_MSG_PREFIX}AOCL-DLP symlink from ${SYMLNK_SRC} to ${SYMLNK_DST} will be created.")

    # removed if condition for consistency with onednn
    # if(EXISTS ${SYMLNK_DST})
    #   add_custom_target(zendnnl-deps-aocldlp ALL
    #     COMMAND ${CMAKE_COMMAND} -E rm -rf "${SYMLNK_DST}"
    #     COMMAND ${CMAKE_COMMAND} -E create_symlink "${SYMLNK_SRC}" "${SYMLNK_DST}")
    # else()
    #   add_custom_target(zendnnl-deps-aocldlp ALL
    #     COMMAND ${CMAKE_COMMAND} -E create_symlink "${SYMLNK_SRC}" "${SYMLNK_DST}")
    # endif()

    add_custom_target(zendnnl-deps-aocldlp ALL
      COMMAND ${CMAKE_COMMAND} -E rm -rf "${SYMLNK_DST}"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "${SYMLNK_SRC}" "${SYMLNK_DST}")
  endif()

  list(APPEND ZENDNNL_DEPS "zendnnl-deps-aocldlp")

  # Manual interface for AOCL-DLP libraries
  # if (NOT ZENDNNL_STANDALONE_BUILD)
  #   if(NOT ZENDNNL_AOCLDLP_INJECTED)
  #     set(ZENDNNL_AOCLDLP_INC_DIR "${CMAKE_INSTALL_PREFIX}/deps/aocldlp/include")
  #     set(ZENDNNL_AOCLDLP_LIB_DIR "${CMAKE_INSTALL_PREFIX}/deps/aocldlp/lib")

  #     if(NOT EXISTS ${ZENDNNL_AOCLDLP_INC_DIR})
  #       file(MAKE_DIRECTORY ${ZENDNNL_AOCLDLP_INC_DIR})
  #     endif()

  #     add_library(zendnnl_aocldlp_static_deps STATIC IMPORTED GLOBAL)
  #     add_dependencies(zendnnl_aocldlp_static_deps zendnnl-deps-aocldlp)
  #     set_target_properties(zendnnl_aocldlp_static_deps
  #       PROPERTIES IMPORTED_LOCATION "${ZENDNNL_AOCLDLP_LIB_DIR}/libaocl_dlp.a"
  #                  INCLUDE_DIRECTORIES "${ZENDNNL_AOCLDLP_INC_DIR}"
  #                  INTERFACE_INCLUDE_DIRECTORIES "${ZENDNNL_AOCLDLP_INC_DIR}")

  #     add_library(aocldlp::aocl_dlp_static ALIAS zendnnl_aocldlp_static_deps)

  #     list(APPEND ZENDNNL_LINK_LIBS "aocldlp::aocl_dlp_static")
  #     list(APPEND ZENDNNL_INCLUDE_DIRECTORIES ${ZENDNNL_AOCLDLP_INC_DIR})
  #   endif()
  # endif()
else()
  message(DEBUG "${ZENDNNL_MSG_PREFIX}Building AOCL-DLP will be skipped.")
endif()
