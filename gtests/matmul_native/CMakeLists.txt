# ********************************************************************************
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

# Native BRGEMM over native-layout weights: layout rule and route, layout
# and weight view, the format, family and route tables, the engines and
# what the machine gives of them, block descriptions and encode policies,
# INT8 (per-channel
# and per-group), s4 weights, FP32, F16, epilogue, route parity, refused
# calls, what matmul_direct's checks take for it, weights of any N, gated
# calls over the plain layout, planner config and tuning file, the family
# modules' key tables, plan, cost model, partition and execution, hardening,
# weight lifetime and group-matmul scope suites; families/ holds a data
# type's key docs and the tests of its module's rules and cost terms.
# Appended to the parent `gtests` target.
target_sources(gtests
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/native_brgemm_test_utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_layout_rule.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_format.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_engine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_block.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_fp32.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_f16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_int8.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_int8_group.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_int8_scales.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_int8_fused_dq.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_ggml.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_int4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_epilogue.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_parity.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_refusal.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_checks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_any_n.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_gated_pack.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_config.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_family_keys.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_tuning_plan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/families/test_native_tuning_plan_int8.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_cost_model.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/families/test_native_cost_model_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/families/test_native_cost_model_int8.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/families/test_native_cost_model_int4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_tuning_rules.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/families/test_native_tuning_rules_int4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_tuning_partition.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_tuning_exec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_hardening.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_weight_lifetime.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_brgemm_group.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_matmul_dispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_gemv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_gemv_operands.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_one_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_postop_chain.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_cache_fallback.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_prepack.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_quantized_linear.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_native_batched.cpp)

# The offline tuner's schema fixture, which NativeConfigSchema compares with
# the planner's schema.
get_filename_component(native_tuner_schema
  "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/native_brgemm_tuning/fixtures/schema_dump.json"
  ABSOLUTE)
target_compile_definitions(gtests
  PRIVATE "ZENDNNL_TUNER_SCHEMA=\"${native_tuner_schema}\"")

# The op perf utility's synthetic machine, whose values the machine model
# tests of NativeConfigTuningFile read.
get_filename_component(native_example_ceilings
  "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/op_perf_utility/tests/fixtures/example_ceilings.json"
  ABSOLUTE)
target_compile_definitions(gtests
  PRIVATE "ZENDNNL_EXAMPLE_CEILINGS=\"${native_example_ceilings}\"")
