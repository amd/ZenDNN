# BRGEMM loopers (tile loops + OMP) and the loopers of the GEMV kernels
set(sources
  native_brgemm_looper.cpp
  native_partition.cpp)

set(headers
  native_brgemm_looper.hpp
  native_engine_session.hpp
  native_exec.hpp
  native_exec_traits.hpp
  native_family_exec.hpp
  native_family_traits.hpp
  native_partition.hpp)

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
