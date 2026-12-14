# Data-type modules of the native BRGEMM: a folder per data type (keys, plan
# rules, cost terms, plan fields, operand preparation, block traits, M = 1
# kernels, INT8 calls and tiles), on the generic planner and looper
set(sources
  bf16/bf16_keys.cpp
  bf16/bf16_plan.cpp
  f16/f16_exec.cpp
  f16/f16_keys.cpp
  f16/f16_ph_plan.cpp
  f16/f16_plan.cpp
  ggml/q4_0/q4_0_keys.cpp
  ggml/q4_0/q4_0_plan.cpp
  ggml/q4_k/q4_k_keys.cpp
  ggml/q4_k/q4_k_plan.cpp
  int4/int4_keys.cpp
  int4/int4_plan.cpp
  int8/int8_call.cpp
  int8/int8_channel_tile.cpp
  int8/int8_cost.cpp
  int8/int8_group_tile.cpp
  int8/int8_keys.cpp
  int8/int8_plan.cpp
  int8/int8_s4_plan.cpp
  int8/int8_tile.cpp)

set(headers
  bf16/bf16_exec.hpp
  bf16/bf16_keys.hpp
  bf16/bf16_plan.hpp
  bf16/bf16_traits.hpp
  f16/f16_exec.hpp
  f16/f16_keys.hpp
  f16/f16_plan.hpp
  f16/f16_sources.hpp
  f32/f32_exec.hpp
  f32/f32_plan.hpp
  ggml/q4_0/q4_0_keys.hpp
  ggml/q4_0/q4_0_plan.hpp
  ggml/q4_k/q4_k_keys.hpp
  ggml/q4_k/q4_k_plan.hpp
  ggml/q8_0/q8_0_plan.hpp
  int4/int4_keys.hpp
  int4/int4_plan.hpp
  int8/int8_call.hpp
  int8/int8_exec.hpp
  int8/int8_keys.hpp
  int8/int8_plan.hpp
  int8/int8_plan_fields.hpp
  int8/int8_s4_plan.hpp
  int8/int8_src_quant.hpp
  int8/int8_tile.hpp
  int8/int8_tile_internal.hpp
  int8/int8_tile_plan.hpp
  int8/int8_uarch.hpp
  native_uarch_flags.hpp)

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
