/********************************************************************************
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

#include "lowoha_reorder_example.hpp"
#include "common/op_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

namespace zendnnl {
namespace examples {

// Helper function to convert float32 to bf16 (as uint16_t)
static inline uint16_t float_to_bf16(float val) {
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(float));
    // Round-to-nearest-even
    uint32_t lsb = (bits >> 16) & 1;
    uint32_t rounding_bias = 0x7FFF + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

// Helper function to convert bf16 (as uint16_t) to float32
static inline float bf16_to_float(uint16_t val) {
    uint32_t bits = static_cast<uint32_t>(val) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

int run_lowoha_reorder_bf16_to_int8_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: BF16 to INT8 Quantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input values (float32): ");
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
            // std::cout << std::setw(6) << input_f32_ref[i] << " ";
            // if ((i + 1) % 8 == 0) std::cout << std::endl;
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Quantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info(
                "Formula: int8_val = clamp(round(bf16_val / scale) + "
                "zero_point, -128, 127)");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // // Print results
        // log_info("Output INT8 values: ");
        // for (size_t i = 0; i < nelems; ++i) {
        //   std::cout << std::setw(5) << static_cast<int>(output_int8[i]) << " ";
        //   if ((i + 1) % 8 == 0) std::cout << std::endl;
        // }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32_ref[i] / scale) + zero_point);
            expected = std::max(-128, std::min(127, expected));
            if (output_int8[i] != static_cast<int8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_int8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("BF16 to INT8 quantization test PASSED!");
        } else {
            log_error("BF16 to INT8 quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_int8_to_bf16_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: INT8 to BF16 Dequantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create INT8 input data
        std::vector<int8_t> input_int8
                = {-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

        // log_info("Input INT8 values: ");
        // for (size_t i = 0; i < nelems; ++i) {
        //   std::cout << std::setw(5) << static_cast<int>(input_int8[i]) << " ";
        //   if ((i + 1) % 8 == 0) std::cout << std::endl;
        // }

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Dequantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info("Formula: bf16_val = (int8_val - zero_point) * scale");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Print results
        log_info("Output BF16 values (as float32): ");
        for (size_t i = 0; i < nelems; ++i) {
            //float val = bf16_to_float(output_bf16[i]);
            // std::cout << std::setw(6) << val << " ";
            // if ((i + 1) % 8 == 0) std::cout << std::endl;
        }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float expected
                    = (static_cast<float>(input_int8[i]) - zero_point) * scale;
            float actual = bf16_to_float(output_bf16[i]);
            // Allow small tolerance due to bf16 precision
            if (std::abs(actual - expected) > 0.0001f) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", actual);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("INT8 to BF16 dequantization test PASSED!");
        } else {
            log_error("INT8 to BF16 dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_bf16_to_uint8_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: BF16 to UINT8 Quantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 128; // Typical zero-point for uint8

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input values (float32): ");
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<uint8_t> output_uint8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::u8;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Quantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info(
                "Formula: uint8_val = clamp(round(bf16_val / scale) + "
                "zero_point, 0, 255)");

        // Execute reorder
        status_t status = reorder_direct(
                input_bf16.data(), output_uint8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32_ref[i] / scale) + zero_point);
            expected = std::max(0, std::min(255, expected));
            if (output_uint8[i] != static_cast<uint8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_uint8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("BF16 to UINT8 quantization test PASSED!");
        } else {
            log_error("BF16 to UINT8 quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_uint8_to_bf16_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: UINT8 to BF16 Dequantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 128; // Typical zero-point for uint8

        // Create UINT8 input data
        std::vector<uint8_t> input_uint8 = {120, 122, 124, 126, 128, 130, 132,
                134, 136, 138, 140, 142, 144, 146, 148, 150};

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::u8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Dequantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info("Formula: bf16_val = (uint8_val - zero_point) * scale");

        // Execute reorder
        status_t status = reorder_direct(
                input_uint8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Print results
        log_info("Output BF16 values (as float32): ");
        for (size_t i = 0; i < nelems; ++i) {
            // float val = bf16_to_float(output_bf16[i]);
        }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float expected
                    = (static_cast<float>(input_uint8[i]) - zero_point) * scale;
            float actual = bf16_to_float(output_bf16[i]);
            // Allow small tolerance due to bf16 precision
            if (std::abs(actual - expected) > 0.0001f) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", actual);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("UINT8 to BF16 dequantization test PASSED!");
        } else {
            log_error("UINT8 to BF16 dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 1: Per-Tensor Scale and Zero-Point
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_per_tensor_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Tensor Quantization");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-tensor: single scale and zero_point for entire tensor
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-tensor: dims = {1, 1} for 2D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1}; // per-tensor for 2D

        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, 1}; // per-tensor for 2D

        log_info(
                "Granularity: per-tensor (scale.dims={1,1}, "
                "zero_point.dims={1,1})");
        log_info("scale=", scale, ", zero_point=", zero_point);
        log_info(
                "Formula: int8_val = clamp(round(bf16_val / scale) + "
                "zero_point, -128, 127)");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32_ref[i] / scale) + zero_point);
            expected = std::max(-128, std::min(127, expected));
            if (output_int8[i] != static_cast<int8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_int8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("Per-Tensor quantization test PASSED!");
        } else {
            log_error("Per-Tensor quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 2: Per-Channel Scale and Zero-Point
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_per_channel_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Channel Quantization");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        // Per-channel means one scale/zp per column (N channels)
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-channel: different scale and zero_point per channel (column)
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-channel: dims = {1, N} for 2D (N values, one per column)
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, N}; // per-channel for 2D

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, N}; // per-channel for 2D

        log_info("Granularity: per-channel (scale.dims={1,", N,
                "}, zero_point.dims={1,", N, "})");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - each column uses its own scale/zp
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_j = scales[j];
                int32_t zp_j = zero_points[j];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32_ref[idx] / scale_j) + zp_j);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_j, ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Channel quantization test PASSED!");
        } else {
            log_error("Per-Channel quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 3: Per-Group Scale and Zero-Point
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_per_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Group Quantization");
        log_info("========================================");

        // Test parameters: 2D matrix [M=8, N=4]
        // Per-group: divide M (rows) into G groups
        // dims = {G, N} means G*N total values (each group has N scale/zp values)
        // group_size = M/G
        constexpr int64_t M = 8;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // Number of groups
        constexpr int64_t group_size = M / G; // 4 rows per group
        constexpr size_t nelems = M * N;

        // Per-group: G*N values (each group has different scale/zp per column)
        // Layout: [group0_col0, group0_col1, group0_col2, group0_col3, group1_col0, ...]
        std::vector<float> scales = {
                0.25f, 0.5f, 0.75f, 1.0f, // Group 0: different scale per column
                0.5f, 1.0f, 1.5f, 2.0f // Group 1: different scale per column
        };
        std::vector<int32_t> zero_points = {
                0, 5, -5, 10, // Group 0: different zp per column
                -10, 0, 5, 15 // Group 1: different zp per column
        };

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref = {// Group 0 (rows 0-3)
                -2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f,
                3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f,
                // Group 1 (rows 4-7)
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 0.5f, 1.0f,
                1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Groups: G=", G, " groups of ", group_size, " rows each");
        log_info("Per-group dims: {", G, ", ", N, "} = ", G * N,
                " total scale/zp values");

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-group: dims = {G, N} for 2D (G*N total values)
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {G, N}; // G groups × N columns

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {G, N}; // G groups × N columns

        log_info("Granularity: per-group (dims={", G, ", ", N, "})");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - each row-group uses its own scale/zp per column
        // Index into scale/zp: group_idx * N + col
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_idx = i / group_size; // Group by row
                size_t scale_zp_idx
                        = group_idx * N + j; // Index: group_idx * N + col
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32_ref[idx] / scale_g) + zp_g);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "] (group ",
                            group_idx, "): expected ", expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_g, ", zp=", zp_g, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Group quantization test PASSED!");
        } else {
            log_error("Per-Group quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 3b: Per-Channel-Row Scale and Zero-Point (NEW)
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_per_channel_row_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Channel-Row Quantization");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        // Per-channel-row means one scale/zp per row (same across columns)
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-channel-row: different scale and zero_point per row
        // dims = {M, 1} means M values, one per row
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref = {
                -2.0f, -1.5f, -1.0f, -0.5f, // Row 0: scale=0.25, zp=0
                0.0f, 0.5f, 1.0f, 1.5f, // Row 1: scale=0.5, zp=10
                2.0f, 2.5f, 3.0f, 3.5f, // Row 2: scale=0.75, zp=-10
                4.0f, 4.5f, 5.0f, 5.5f // Row 3: scale=1.0, zp=5
        };

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel-row scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel-row zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-channel-row: dims = {M, 1} for 2D (M values, one per row)
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row

        log_info("Granularity: per-channel-row (scale.dims={", M,
                ",1}, zero_point.dims={", M, ",1})");
        log_info("Each row uses the same scale/zp for all columns");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - each row uses its own scale/zp (same for all columns in that row)
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_i = scales[i]; // Index by row
                int32_t zp_i = zero_points[i]; // Index by row
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32_ref[idx] / scale_i) + zp_i);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_i, ", zp=", zp_i, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Channel-Row quantization test PASSED!");
        } else {
            log_error("Per-Channel-Row quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 3c: Per-Group-Col Scale and Zero-Point (NEW)
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_per_group_col_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Group-Col Quantization");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=8]
        // Per-group-col: divide N (columns) into G groups
        // dims = {M, G} means M*G total values (each row has G scale/zp values)
        // group_size = N/G
        constexpr int64_t M = 4;
        constexpr int64_t N = 8;
        constexpr int64_t G = 2; // Number of column groups
        constexpr int64_t group_size = N / G; // 4 columns per group
        constexpr size_t nelems = M * N;

        // Per-group-col: M*G values (each row has different scale/zp per column group)
        // Layout: [row0_group0, row0_group1, row1_group0, row1_group1, ...]
        std::vector<float> scales = {
                0.25f, 0.5f, // Row 0: group0=0.25, group1=0.5
                0.5f, 1.0f, // Row 1: group0=0.5, group1=1.0
                0.75f, 1.5f, // Row 2: group0=0.75, group1=1.5
                1.0f, 2.0f // Row 3: group0=1.0, group1=2.0
        };
        std::vector<int32_t> zero_points = {
                0, 5, // Row 0
                -5, 10, // Row 1
                5, -10, // Row 2
                10, 0 // Row 3
        };

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref
                = {// Row 0: cols 0-3 use group0, cols 4-7 use group1
                        -2.0f, -1.5f, -1.0f, -0.5f, 0.5f, 1.0f, 1.5f, 2.0f,
                        // Row 1
                        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f,
                        // Row 2
                        2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f,
                        // Row 3
                        4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Column groups: G=", G, " groups of ", group_size,
                " columns each");
        log_info("Per-group-col dims: {", M, ", ", G, "} = ", M * G,
                " total scale/zp values");

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-group-col: dims = {M, G} for 2D (M*G total values)
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, G}; // per-group-col

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, G}; // per-group-col

        log_info("Granularity: per-group-col (dims={", M, ", ", G, "})");
        log_info("Each row has ", G, " scale/zp values, columns are grouped");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - each column-group within each row uses its own scale/zp
        // Index into scale/zp: row * G + group_col_idx, where group_col_idx = col / group_size
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_col_idx = j / group_size; // Group by column
                size_t scale_zp_idx = i * G
                        + group_col_idx; // Index: row * G + group_col_idx
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32_ref[idx] / scale_g) + zp_g);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "] (col_group ",
                            group_col_idx, "): expected ", expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_g, ", zp=", zp_g, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Group-Col quantization test PASSED!");
        } else {
            log_error("Per-Group-Col quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 4: Mixed Granularity - Per-Tensor Scale + Per-Channel Zero-Point
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_mixed_granularity_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Mixed Granularity");
        log_info("(Per-Tensor Scale + Per-Channel Zero-Point)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Mixed: per-tensor scale, per-channel zero_point
        float scale = 0.5f; // Single scale for all
        std::vector<int32_t> zero_points
                = {0, 5, -5, 10}; // Different zp per channel

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-tensor scale: ", scale);
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-tensor scale: dims = {1, 1} for 2D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        // Per-channel zero_point: dims = {1, N} for 2D
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, N}; // per-channel for 2D

        log_info(
                "Granularity: mixed (scale.dims={1,1} per-tensor, "
                "zero_point.dims={1,",
                N, "} per-channel)");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int32_t zp_j = zero_points[j]; // per-channel zp
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32_ref[idx] / scale) + zp_j);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale, ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Mixed Granularity quantization test PASSED!");
        } else {
            log_error("Mixed Granularity quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 5b: Mixed Granularity - Per-Channel-Row Scale + Per-Group-Row ZP
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_mixed_row_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Mixed Row/Group Granularity");
        log_info("  Scale: per-channel-row {M, 1}");
        log_info("  Zero-point: per-group-row {G, N}");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        // M=4 is divisible by G=2, so 2 groups of 2 rows each
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // Number of row groups
        constexpr int64_t group_size = M / G; // 2 rows per group
        constexpr size_t nelems = M * N;

        // Per-channel-row scale: M values (one per row)
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f}; // M=4 scales

        // Per-group-row zero-point: G*N values
        // Group 0 (rows 0-1): zp for each column
        // Group 1 (rows 2-3): zp for each column
        std::vector<int32_t> zero_points
                = {// Group 0: 4 values (one per column)
                        0, 5, 10, 15,
                        // Group 1: 4 values (one per column)
                        -10, -5, 0, 5};

        // Create BF16 input data
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref = {// Row 0 (scale=0.25, group 0 zps)
                1.0f, 2.0f, 3.0f, 4.0f,
                // Row 1 (scale=0.5, group 0 zps)
                -1.0f, 0.0f, 1.0f, 2.0f,
                // Row 2 (scale=0.75, group 1 zps)
                3.0f, 6.0f, 9.0f, 12.0f,
                // Row 3 (scale=1.0, group 1 zps)
                -5.0f, -2.5f, 0.0f, 2.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Scale dims: [", M, ", 1] (per-channel-row)");
        log_info("Zero-point dims: [", G, ", ", N, "] (per-group-row)");
        log_info("Row group size: ", group_size);

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-channel-row scale: dims = {M, 1}
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {M, 1};

        // Per-group-row zero-point: dims = {G, N}
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {G, N};

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t row = 0; row < M; ++row) {
            float scale = scales[row]; // per-channel-row: index by row
            int64_t group_idx = row / group_size; // which row group
            for (int64_t col = 0; col < N; ++col) {
                size_t idx = row * N + col;
                size_t zp_idx
                        = group_idx * N + col; // per-group-row: group*N + col
                int32_t zp = zero_points[zp_idx];

                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32_ref[idx] / scale) + zp);
                expected = std::max(-128, std::min(127, expected));

                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", row, ", ", col, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale, ", zp=", zp, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Mixed Row/Group quantization test PASSED!");
        } else {
            log_error("Mixed Row/Group quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 5: Batched MatMul - Single Per-Tensor Scale/ZP for All Batches
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_batched_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Batched with Shared Scale/ZP");
        log_info("========================================");

        // Test parameters: 3D batched matrix [batch=4, M=2, N=4]
        constexpr int64_t batch = 4;
        constexpr int64_t M = 2;
        constexpr int64_t N = 4;
        constexpr size_t nelems = batch * M * N;

        // Single per-tensor scale and zero_point shared across ALL batches
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create BF16 input data (4 batches, each 2x4 matrix)
        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref = {// Batch 0
                -2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f,
                // Batch 1
                2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f,
                // Batch 2
                -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f,
                // Batch 3
                3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f};

        log_info("Input shape: [", batch, ", ", M, ", ", N, "] = ", nelems,
                " elements");
        log_info("Single scale=", scale, " and zero_point=", zero_point,
                " for ALL batches");

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape
                = std::vector<int64_t> {batch, M, N}; // 3D batched matrix
        params.dst_shape
                = std::vector<int64_t> {batch, M, N}; // Must match src_shape

        // Per-tensor: dims = {1, 1, 1} for 3D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1, 1}; // per-tensor for 3D

        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1, 1}; // per-tensor for 3D

        log_info("Granularity: per-tensor (dims={1,1,1}, shared across all ",
                batch, " batches)");

        // Execute reorder
        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - all batches use the same scale/zp
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t j = 0; j < N; ++j) {
                    size_t idx = b * (M * N) + i * N + j;
                    int32_t expected = static_cast<int32_t>(
                            std::nearbyint(input_f32_ref[idx] / scale)
                            + zero_point);
                    expected = std::max(-128, std::min(127, expected));
                    if (output_int8[idx] != static_cast<int8_t>(expected)) {
                        log_error("Mismatch at [batch=", b, ", ", i, ", ", j,
                                "]: expected ", expected, ", got ",
                                static_cast<int>(output_int8[idx]));
                        all_correct = false;
                    }
                }
            }
        }

        if (all_correct) {
            log_info("Batched quantization test PASSED!");
            log_info("Successfully applied single scale/zp to all ", batch,
                    " batches");
        } else {
            log_error("Batched quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Dequantization Tests (INT8 -> BF16)
//==============================================================================

//==============================================================================
// Test 6: Per-Tensor Dequantization (S8 -> BF16)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_per_tensor_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Tensor Dequantization (S8->BF16)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-tensor: single scale and zero_point for entire tensor
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create INT8 input data
        std::vector<int8_t> input_int8
                = {-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-tensor: dims = {1, 1} for 2D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1}; // per-tensor for 2D

        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, 1}; // per-tensor for 2D

        log_info(
                "Granularity: per-tensor (scale.dims={1,1}, "
                "zero_point.dims={1,1})");
        log_info("scale=", scale, ", zero_point=", zero_point);
        log_info("Formula: bf16_val = (int8_val - zero_point) * scale");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float expected
                    = (static_cast<float>(input_int8[i]) - zero_point) * scale;
            float actual = bf16_to_float(output_bf16[i]);
            if (std::abs(actual - expected) > 0.01f) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", actual);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("Per-Tensor dequantization test PASSED!");
        } else {
            log_error("Per-Tensor dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 7: Per-Channel Dequantization (S8 -> BF16)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_per_channel_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Channel Dequantization (S8->BF16)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-channel: different scale and zero_point per channel (column)
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        // Create INT8 input data
        std::vector<int8_t> input_int8
                = {-8, -3, 0, 5, 0, 1, -2, 6, 4, 5, 4, 7, 8, 15, 10, 10};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-channel: dims = {1, N} for 2D (N values, one per column)
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, N}; // per-channel for 2D

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, N}; // per-channel for 2D

        log_info("Granularity: per-channel (scale.dims={1,", N,
                "}, zero_point.dims={1,", N, "})");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - each column uses its own scale/zp
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_j = scales[j];
                int32_t zp_j = zero_points[j];
                float expected = (static_cast<float>(input_int8[idx]) - zp_j)
                        * scale_j;
                float actual = bf16_to_float(output_bf16[idx]);
                if (std::abs(actual - expected) > 0.01f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", actual, " (scale=", scale_j,
                            ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Channel dequantization test PASSED!");
        } else {
            log_error("Per-Channel dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 8: Per-Group Dequantization (S8 -> BF16)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_per_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Group Dequantization (S8->BF16)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=8, N=4]
        // Per-group: divide M (rows) into G groups
        // dims = {G, N} means G*N total values (each group has N scale/zp values)
        // group_size = M/G
        constexpr int64_t M = 8;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // Number of groups
        constexpr int64_t group_size = M / G; // 4 rows per group
        constexpr size_t nelems = M * N;

        // Per-group: G*N values (each group has different scale/zp per column)
        // Layout: [group0_col0, group0_col1, group0_col2, group0_col3, group1_col0, ...]
        std::vector<float> scales = {
                0.25f, 0.5f, 0.75f, 1.0f, // Group 0: different scale per column
                0.5f, 1.0f, 1.5f, 2.0f // Group 1: different scale per column
        };
        std::vector<int32_t> zero_points = {
                0, 5, -5, 10, // Group 0: different zp per column
                -10, 0, 5, 15 // Group 1: different zp per column
        };

        // Create INT8 input data
        std::vector<int8_t> input_int8 = {// Group 0 (rows 0-3)
                -4, -3, -2, -1, 4, 5, 6, 7, 2, 3, 4, 5, 1, 2, 3, 4,
                // Group 1 (rows 4-7)
                10, 11, 12, 13, 14, 15, 16, 17, 13, 14, 15, 16, 12, 13, 14, 15};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Groups: G=", G, " groups of ", group_size, " rows each");
        log_info("Per-group dims: {", G, ", ", N, "} = ", G * N,
                " total scale/zp values");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-group: dims = {G, N} for 2D (G*N total values)
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {G, N}; // G groups × N columns

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {G, N}; // G groups × N columns

        log_info("Granularity: per-group (dims={", G, ", ", N, "})");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - each row-group uses its own scale/zp per column
        // Index into scale/zp: group_idx * N + col
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_idx = i / group_size; // Group by row
                size_t scale_zp_idx
                        = group_idx * N + j; // Index: group_idx * N + col
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                float expected = (static_cast<float>(input_int8[idx]) - zp_g)
                        * scale_g;
                float actual = bf16_to_float(output_bf16[idx]);
                if (std::abs(actual - expected) > 0.01f) {
                    log_error("Mismatch at [", i, ",", j, "] (group ",
                            group_idx, "): expected ", expected, ", got ",
                            actual, " (scale=", scale_g, ", zp=", zp_g, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Group dequantization test PASSED!");
        } else {
            log_error("Per-Group dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 8b: Per-Channel-Row Dequantization (S8 -> BF16) (NEW)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_per_channel_row_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Channel-Row Dequantization (S8->BF16)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-channel-row: different scale and zero_point per row
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        // Create INT8 input data
        std::vector<int8_t> input_int8 = {
                -8, -6, -4, -2, // Row 0: scale=0.25, zp=0
                0, 1, 2, 3, // Row 1: scale=0.5, zp=10
                4, 5, 6, 7, // Row 2: scale=0.75, zp=-10
                8, 9, 10, 11 // Row 3: scale=1.0, zp=5
        };

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel-row scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel-row zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-channel-row: dims = {M, 1} for 2D (M values, one per row)
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row

        log_info("Granularity: per-channel-row (scale.dims={", M,
                ",1}, zero_point.dims={", M, ",1})");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - each row uses its own scale/zp
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_i = scales[i];
                int32_t zp_i = zero_points[i];
                float expected = (static_cast<float>(input_int8[idx]) - zp_i)
                        * scale_i;
                float actual = bf16_to_float(output_bf16[idx]);
                if (std::abs(actual - expected) > 0.01f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", actual, " (scale=", scale_i,
                            ", zp=", zp_i, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Channel-Row dequantization test PASSED!");
        } else {
            log_error("Per-Channel-Row dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 8c: Per-Group-Col Dequantization (S8 -> BF16) (NEW)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_per_group_col_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Group-Col Dequantization (S8->BF16)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=8]
        // Per-group-col: divide N (columns) into G groups
        constexpr int64_t M = 4;
        constexpr int64_t N = 8;
        constexpr int64_t G = 2; // Number of column groups
        constexpr int64_t group_size = N / G; // 4 columns per group
        constexpr size_t nelems = M * N;

        // Per-group-col: M*G values
        std::vector<float> scales = {
                0.25f, 0.5f, // Row 0
                0.5f, 1.0f, // Row 1
                0.75f, 1.5f, // Row 2
                1.0f, 2.0f // Row 3
        };
        std::vector<int32_t> zero_points = {
                0, 5, // Row 0
                -5, 10, // Row 1
                5, -10, // Row 2
                10, 0 // Row 3
        };

        // Create INT8 input data
        std::vector<int8_t> input_int8 = {// Row 0
                -8, -6, -4, -2, 4, 6, 8, 10,
                // Row 1
                0, 1, 2, 3, 8, 9, 10, 11,
                // Row 2
                4, 5, 6, 7, 12, 13, 14, 15,
                // Row 3
                8, 9, 10, 11, 16, 17, 18, 19};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Column groups: G=", G, " groups of ", group_size,
                " columns each");
        log_info("Per-group-col dims: {", M, ", ", G, "} = ", M * G,
                " total scale/zp values");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-group-col: dims = {M, G} for 2D
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, G}; // per-group-col

        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, G}; // per-group-col

        log_info("Granularity: per-group-col (dims={", M, ", ", G, "})");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_col_idx = j / group_size;
                size_t scale_zp_idx = i * G + group_col_idx;
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                float expected = (static_cast<float>(input_int8[idx]) - zp_g)
                        * scale_g;
                float actual = bf16_to_float(output_bf16[idx]);
                if (std::abs(actual - expected) > 0.01f) {
                    log_error("Mismatch at [", i, ",", j, "] (col_group ",
                            group_col_idx, "): expected ", expected, ", got ",
                            actual, " (scale=", scale_g, ", zp=", zp_g, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Group-Col dequantization test PASSED!");
        } else {
            log_error("Per-Group-Col dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 9: Mixed Granularity Dequantization (S8 -> BF16)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_mixed_granularity_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Mixed Granularity Dequantization (S8->BF16)");
        log_info("(Per-Tensor Scale + Per-Channel Zero-Point)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Mixed: per-tensor scale, per-channel zero_point
        float scale = 0.5f; // Single scale for all
        std::vector<int32_t> zero_points
                = {0, 5, -5, 10}; // Different zp per channel

        // Create INT8 input data
        std::vector<int8_t> input_int8
                = {-4, 2, -7, 9, 0, 6, -3, 13, 4, 10, 1, 17, 8, 14, 5, 21};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-tensor scale: ", scale);
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N}; // 2D matrix
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape

        // Per-tensor scale: dims = {1, 1} for 2D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        // Per-channel zero_point: dims = {1, N} for 2D
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, N}; // per-channel for 2D

        log_info(
                "Granularity: mixed (scale.dims={1,1} per-tensor, "
                "zero_point.dims={1,",
                N, "} per-channel)");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int32_t zp_j = zero_points[j]; // per-channel zp
                float expected
                        = (static_cast<float>(input_int8[idx]) - zp_j) * scale;
                float actual = bf16_to_float(output_bf16[idx]);
                if (std::abs(actual - expected) > 0.01f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", actual, " (scale=", scale,
                            ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Mixed Granularity dequantization test PASSED!");
        } else {
            log_error("Mixed Granularity dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 9b: Mixed Row/Group Dequantization (S8 -> BF16)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_mixed_row_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: S8 to BF16 Mixed Row/Group");
        log_info("  Scale: per-channel-row {M, 1}");
        log_info("  Zero-point: per-group-row {G, N}");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // Number of row groups
        constexpr int64_t group_size = M / G; // 2 rows per group
        constexpr size_t nelems = M * N;

        // Per-channel-row scale: M values (one per row)
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f}; // M=4 scales

        // Per-group-row zero-point: G*N values
        std::vector<int32_t> zero_points
                = {// Group 0: 4 values (one per column)
                        0, 5, 10, 15,
                        // Group 1: 4 values (one per column)
                        -10, -5, 0, 5};

        // Create S8 input data (quantized values)
        std::vector<int8_t> input_s8 = {// Row 0
                4, 13, 22, 31,
                // Row 1
                3, 5, 12, 19,
                // Row 2
                -6, 3, 12, 21,
                // Row 3
                -15, -8, 0, 8};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Scale dims: [", M, ", 1] (per-channel-row)");
        log_info("Zero-point dims: [", G, ", ", N, "] (per-group-row)");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-channel-row scale: dims = {M, 1}
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {M, 1};

        // Per-group-row zero-point: dims = {G, N}
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {G, N};

        // Execute reorder
        status_t status
                = reorder_direct(input_s8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        // Dequant formula: output = (input - zp) * scale
        log_info("Verification:");
        bool all_correct = true;
        constexpr float tolerance = 0.1f;
        for (int64_t row = 0; row < M; ++row) {
            float scale = scales[row];
            int64_t group_idx = row / group_size;
            for (int64_t col = 0; col < N; ++col) {
                size_t idx = row * N + col;
                size_t zp_idx = group_idx * N + col;
                int32_t zp = zero_points[zp_idx];

                float expected
                        = (static_cast<float>(input_s8[idx]) - zp) * scale;
                float actual = bf16_to_float(output_bf16[idx]);

                if (std::abs(actual - expected) > tolerance) {
                    log_error("Mismatch at [", row, ", ", col, "]: expected ",
                            expected, ", got ", actual, " (scale=", scale,
                            ", zp=", zp, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Mixed Row/Group dequantization test PASSED!");
        } else {
            log_error("Mixed Row/Group dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 10: Batched Dequantization (S8 -> BF16)
//==============================================================================
int run_lowoha_reorder_s8_to_bf16_batched_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Batched Dequantization (S8->BF16)");
        log_info("========================================");

        // Test parameters: 3D batched matrix [batch=4, M=2, N=4]
        constexpr int64_t batch = 4;
        constexpr int64_t M = 2;
        constexpr int64_t N = 4;
        constexpr size_t nelems = batch * M * N;

        // Single per-tensor scale and zero_point shared across ALL batches
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create INT8 input data (4 batches, each 2x4 matrix)
        std::vector<int8_t> input_int8 = {// Batch 0
                -4, -3, -2, -1, 0, 1, 2, 3,
                // Batch 1
                4, 5, 6, 7, 8, 9, 10, 11,
                // Batch 2
                -2, -1, 0, 1, 2, 3, 4, 5,
                // Batch 3
                6, 7, 8, 9, 10, 11, 12, 13};

        log_info("Input shape: [", batch, ", ", M, ", ", N, "] = ", nelems,
                " elements");
        log_info("Single scale=", scale, " and zero_point=", zero_point,
                " for ALL batches");

        // Output buffer
        std::vector<uint16_t> output_bf16(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape
                = std::vector<int64_t> {batch, M, N}; // 3D batched matrix
        params.dst_shape
                = std::vector<int64_t> {batch, M, N}; // Must match src_shape

        // Per-tensor: dims = {1, 1, 1} for 3D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1, 1}; // per-tensor for 3D

        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1, 1}; // per-tensor for 3D

        log_info("Granularity: per-tensor (dims={1,1,1}, shared across all ",
                batch, " batches)");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - all batches use the same scale/zp
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t j = 0; j < N; ++j) {
                    size_t idx = b * (M * N) + i * N + j;
                    float expected
                            = (static_cast<float>(input_int8[idx]) - zero_point)
                            * scale;
                    float actual = bf16_to_float(output_bf16[idx]);
                    if (std::abs(actual - expected) > 0.01f) {
                        log_error("Mismatch at [batch=", b, ", ", i, ", ", j,
                                "]: expected ", expected, ", got ", actual);
                        all_correct = false;
                    }
                }
            }
        }

        if (all_correct) {
            log_info("Batched dequantization test PASSED!");
            log_info("Successfully applied single scale/zp to all ", batch,
                    " batches");
        } else {
            log_error("Batched dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Strided Memory Layout Tests
//==============================================================================

//==============================================================================
// Test 11: Strided 2D Matrix (BF16 -> S8)
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_strided_2d_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Strided 2D Matrix (BF16->S8)");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4] embedded in larger memory [M=4, N=8]
        // We want to extract every other column (stride_N = 2)
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr int64_t src_row_stride = 8; // Source has 8 columns per row
        constexpr int64_t src_col_stride = 2; // Extract every 2nd column
        constexpr size_t nelems = M * N;
        constexpr size_t src_total_size = M * src_row_stride;

        // Per-tensor scale and zero_point
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create source BF16 data in strided layout (4x8 matrix)
        // We'll read columns 0, 2, 4, 6 from each row
        std::vector<uint16_t> src_bf16(src_total_size);

        // Fill entire source buffer with recognizable pattern
        std::vector<float> src_f32_full
                = {// Row 0: cols 0,1,2,3,4,5,6,7 (we extract 0,2,4,6)
                        -2.0f, 99.0f, -1.5f, 99.0f, -1.0f, 99.0f, -0.5f, 99.0f,
                        // Row 1
                        0.0f, 99.0f, 0.5f, 99.0f, 1.0f, 99.0f, 1.5f, 99.0f,
                        // Row 2
                        2.0f, 99.0f, 2.5f, 99.0f, 3.0f, 99.0f, 3.5f, 99.0f,
                        // Row 3
                        4.0f, 99.0f, 4.5f, 99.0f, 5.0f, 99.0f, 5.5f, 99.0f};

        // Expected values (extracted columns: 0, 2, 4, 6 from each row)
        std::vector<float> expected_f32
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Source layout: [4, 8] (contiguous)");
        log_info("Logical shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Strides: [", src_row_stride, ", ", src_col_stride,
                "] (extract every 2nd column)");

        for (size_t i = 0; i < src_total_size; ++i) {
            src_bf16[i] = float_to_bf16(src_f32_full[i]);
        }

        // Output buffer (contiguous)
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N}; // Logical shape
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape
        params.src_strides = std::vector<int64_t> {
                src_row_stride, src_col_stride}; // Strided access

        // Per-tensor quantization: dims = {1, 1} for 2D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("scale=", scale, ", zero_point=", zero_point);

        // Execute reorder
        status_t status
                = reorder_direct(src_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(expected_f32[idx] / scale) + zero_point);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]));
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Strided 2D quantization test PASSED!");
            log_info("Successfully read strided data [stride_M=",
                    src_row_stride, ", stride_N=", src_col_stride, "]");
        } else {
            log_error("Strided 2D quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 12: Strided 3D Batched Matrix (BF16 -> S8)
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_strided_3d_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Strided 3D Batched Matrix (BF16->S8)");
        log_info("========================================");

        // Test parameters: 3D matrix [batch=2, M=2, N=3] embedded in larger memory
        // Source layout: [batch=4, M=4, N=4] but we only use part of it with strides
        constexpr int64_t batch = 2;
        constexpr int64_t M = 2;
        constexpr int64_t N = 3;
        constexpr int64_t src_batch_stride
                = 32; // Each batch separated by 32 elements (skip a batch)
        constexpr int64_t src_row_stride = 4; // Each row has 4 elements
        constexpr int64_t src_col_stride = 1; // Contiguous within row
        constexpr size_t nelems = batch * M * N;
        constexpr size_t src_total_size = 64; // 4 batches * 4 rows * 4 cols

        // Per-tensor scale and zero_point
        float scale = 0.25f;
        int32_t zero_point = 5;

        // Create source BF16 data in strided layout
        // We'll read batches 0 and 2 (skip batch 1 and 3), rows 0-1, cols 0-2
        std::vector<float> src_f32_full(src_total_size);

        // Fill with recognizable pattern
        for (size_t i = 0; i < src_total_size; ++i) {
            src_f32_full[i] = static_cast<float>(i) * 0.1f;
        }

        // Expected values based on strided access:
        // Batch 0: [0][0-1][0-2], Batch 1 (skip), Batch 2: [2][0-1][0-2]
        std::vector<float> expected_f32 = {
                // Batch 0: indices 0,1,2 and 4,5,6
                0.0f, 0.1f, 0.2f, // row 0, cols 0-2
                0.4f, 0.5f, 0.6f, // row 1, cols 0-2
                // Batch 2 (offset 32): indices 32,33,34 and 36,37,38
                3.2f, 3.3f, 3.4f, // row 0, cols 0-2
                3.6f, 3.7f, 3.8f // row 1, cols 0-2
        };

        log_info("Source layout: [4, 4, 4] (contiguous, 64 elements)");
        log_info("Logical shape: [", batch, ", ", M, ", ", N, "] = ", nelems,
                " elements");
        log_info("Strides: [", src_batch_stride, ", ", src_row_stride, ", ",
                src_col_stride, "]");
        log_info("(Extracting batches 0,2 skipping 1,3; rows 0-1; cols 0-2)");

        std::vector<uint16_t> src_bf16(src_total_size);
        for (size_t i = 0; i < src_total_size; ++i) {
            src_bf16[i] = float_to_bf16(src_f32_full[i]);
        }

        // Output buffer (contiguous)
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {batch, M, N}; // Logical shape
        params.dst_shape
                = std::vector<int64_t> {batch, M, N}; // Must match src_shape
        params.src_strides = std::vector<int64_t> {src_batch_stride,
                src_row_stride, src_col_stride}; // Strided access

        // Per-tensor quantization: dims = {1, 1, 1} for 3D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1, 1}; // per-tensor for 3D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, 1, 1}; // per-tensor for 3D

        log_info("scale=", scale, ", zero_point=", zero_point);

        // Execute reorder
        status_t status
                = reorder_direct(src_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t j = 0; j < N; ++j) {
                    size_t idx = b * (M * N) + i * N + j;
                    int32_t expected = static_cast<int32_t>(
                            std::nearbyint(expected_f32[idx] / scale)
                            + zero_point);
                    expected = std::max(-128, std::min(127, expected));
                    if (output_int8[idx] != static_cast<int8_t>(expected)) {
                        log_error("Mismatch at [batch=", b, ", ", i, ", ", j,
                                "]: expected ", expected, ", got ",
                                static_cast<int>(output_int8[idx]),
                                " (input=", expected_f32[idx], ")");
                        all_correct = false;
                    }
                }
            }
        }

        if (all_correct) {
            log_info("Strided 3D quantization test PASSED!");
            log_info("Successfully read strided data [stride_batch=",
                    src_batch_stride, ", stride_M=", src_row_stride,
                    ", stride_N=", src_col_stride, "]");
        } else {
            log_error("Strided 3D quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Test 13: Row-Padded Matrix (Common Alignment Use Case)
//==============================================================================
int run_lowoha_reorder_bf16_to_s8_strided_row_padding_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Row-Padded Matrix (BF16->S8)");
        log_info("========================================");

        // Real-world scenario: Matrix with row padding for memory alignment
        // Logical matrix: [M=4, N=6] (24 elements)
        // Physical layout: Each row padded to 8 elements for 64-byte alignment (bf16 = 2 bytes)
        // Total physical size: 4 rows × 8 elements = 32 elements
        constexpr int64_t M = 4;
        constexpr int64_t N = 6;
        constexpr int64_t padded_row_size = 8; // Padded to 8 for alignment
        constexpr int64_t stride_M
                = padded_row_size; // Elements between row starts
        constexpr int64_t stride_N = 1; // Contiguous within row
        constexpr size_t logical_nelems = M * N;
        constexpr size_t physical_size = M * padded_row_size;

        // Per-tensor scale and zero_point
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create source BF16 data with row padding
        // Layout: [data0..data5, pad, pad] [data0..data5, pad, pad] ...
        std::vector<uint16_t> src_bf16(physical_size);
        std::vector<float> src_f32_physical(physical_size);
        std::vector<float> expected_f32(logical_nelems);

        log_info("Logical shape: [M=", M, ", N=", N, "] = ", logical_nelems,
                " elements");
        log_info("Physical layout: [", M, " rows × ", padded_row_size,
                " cols] = ", physical_size, " elements");
        log_info("Strides: [", stride_M, ", ", stride_N,
                "] (row padding for alignment)");
        log_info("");
        log_info("Memory Layout Visualization:");
        log_info("┌────────────────────────────────────────────────┐");

        // Fill source data: actual values in columns 0-5, padding value (99.0) in columns 6-7
        float val = 0.0f;
        size_t expected_idx = 0;
        for (int64_t row = 0; row < M; ++row) {
            std::string row_str = "│ Row " + std::to_string(row) + ": ";
            for (int64_t col = 0; col < padded_row_size; ++col) {
                size_t physical_idx = row * padded_row_size + col;
                if (col < N) {
                    // Actual data
                    src_f32_physical[physical_idx] = val;
                    expected_f32[expected_idx++] = val;
                    row_str += std::to_string(static_cast<int>(val)) + " ";
                    val += 1.0f;
                } else {
                    // Padding (will be skipped by strided access)
                    src_f32_physical[physical_idx] = 99.0f; // Padding value
                    row_str += "[P] ";
                }
            }
            row_str += "│";
            log_info(row_str);
        }
        log_info("└────────────────────────────────────────────────┘");
        log_info("([P] = padding, skipped by strided access)");
        log_info("");

        // Convert to bf16
        for (size_t i = 0; i < physical_size; ++i) {
            src_bf16[i] = float_to_bf16(src_f32_physical[i]);
        }

        // Output buffer (contiguous, no padding)
        std::vector<int8_t> output_int8(logical_nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {
                M, N}; // Logical shape (without padding)
        params.dst_shape = std::vector<int64_t> {M, N}; // Must match src_shape
        params.src_strides = std::vector<int64_t> {
                stride_M, stride_N}; // Strided access to skip padding

        // Per-tensor quantization: dims = {1, 1} for 2D
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Quantization: scale=", scale, ", zero_point=", zero_point);

        // Execute reorder
        status_t status
                = reorder_direct(src_bf16.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results - output should be contiguous [M × N]
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j; // Contiguous output index
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(expected_f32[idx] / scale) + zero_point);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]));
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Row-Padded strided quantization test PASSED!");
            log_info("Successfully extracted [", M, "×", N,
                    "] logical matrix from [", M, "×", padded_row_size,
                    "] physical layout");
            log_info("Output is contiguous: ", logical_nelems,
                    " elements without padding");
        } else {
            log_error("Row-Padded strided quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// FP32 Basic Data Type Conversion Tests
//==============================================================================

int run_lowoha_reorder_f32_to_int8_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 to INT8 Quantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create FP32 input data
        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input values (float32): ");

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Quantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info(
                "Formula: int8_val = clamp(round(f32_val / scale) + "
                "zero_point, -128, 127)");

        // Execute reorder
        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32[i] / scale) + zero_point);
            expected = std::max(-128, std::min(127, expected));
            if (output_int8[i] != static_cast<int8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_int8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("FP32 to INT8 quantization test PASSED!");
        } else {
            log_error("FP32 to INT8 quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_int8_to_f32_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: INT8 to FP32 Dequantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 0;

        // Create INT8 input data
        std::vector<int8_t> input_int8
                = {-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

        // Output buffer
        std::vector<float> output_f32(nelems, 0.0f);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Dequantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info("Formula: f32_val = (int8_val - zero_point) * scale");

        // Execute reorder
        status_t status
                = reorder_direct(input_int8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float expected
                    = (static_cast<float>(input_int8[i]) - zero_point) * scale;
            if (std::abs(output_f32[i] - expected) > 0.0001f) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", output_f32[i]);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("INT8 to FP32 dequantization test PASSED!");
        } else {
            log_error("INT8 to FP32 dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_uint8_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 to UINT8 Quantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 128; // Typical zero-point for uint8

        // Create FP32 input data
        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input values (float32): ");

        // Output buffer
        std::vector<uint8_t> output_uint8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::u8;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Quantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info(
                "Formula: uint8_val = clamp(round(f32_val / scale) + "
                "zero_point, 0, 255)");

        // Execute reorder
        status_t status
                = reorder_direct(input_f32.data(), output_uint8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32[i] / scale) + zero_point);
            expected = std::max(0, std::min(255, expected));
            if (output_uint8[i] != static_cast<uint8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_uint8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("FP32 to UINT8 quantization test PASSED!");
        } else {
            log_error("FP32 to UINT8 quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_uint8_to_f32_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: UINT8 to FP32 Dequantization");
        log_info("========================================");

        // Test parameters
        constexpr size_t nelems = 16;
        float scale = 0.5f;
        int32_t zero_point = 128; // Typical zero-point for uint8

        // Create UINT8 input data
        std::vector<uint8_t> input_uint8 = {120, 122, 124, 126, 128, 130, 132,
                134, 136, 138, 140, 142, 144, 146, 148, 150};

        // Output buffer
        std::vector<float> output_f32(nelems, 0.0f);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::u8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape
                = std::vector<int64_t> {4, 4}; // 4x4 matrix = 16 elements
        params.dst_shape = std::vector<int64_t> {4, 4}; // Must match src_shape
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {1, 1}; // per-tensor for 2D

        log_info("Dequantization parameters: scale=", scale,
                ", zero_point=", zero_point);
        log_info("Formula: f32_val = (uint8_val - zero_point) * scale");

        // Execute reorder
        status_t status
                = reorder_direct(input_uint8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification (expected vs actual):");
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float expected
                    = (static_cast<float>(input_uint8[i]) - zero_point) * scale;
            if (std::abs(output_f32[i] - expected) > 0.0001f) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", output_f32[i]);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("UINT8 to FP32 dequantization test PASSED!");
        } else {
            log_error("UINT8 to FP32 dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// FP32 Granularity Tests
//==============================================================================

int run_lowoha_reorder_f32_to_s8_per_tensor_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Per-Tensor Quantization");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        float scale = 0.5f;
        int32_t zero_point = 0;

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1};

        log_info(
                "Granularity: per-tensor (scale.dims={1,1}, "
                "zero_point.dims={1,1})");
        log_info("scale=", scale, ", zero_point=", zero_point);

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32[i] / scale) + zero_point);
            expected = std::max(-128, std::min(127, expected));
            if (output_int8[i] != static_cast<int8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_int8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("FP32 Per-Tensor quantization test PASSED!");
        } else {
            log_error("FP32 Per-Tensor quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_per_channel_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Per-Channel Quantization");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, N};

        log_info("Granularity: per-channel (scale.dims={1,", N,
                "}, zero_point.dims={1,", N, "})");

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_j = scales[j];
                int32_t zp_j = zero_points[j];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32[idx] / scale_j) + zp_j);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_j, ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Per-Channel quantization test PASSED!");
        } else {
            log_error("FP32 Per-Channel quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_per_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Per-Group Quantization");
        log_info("========================================");

        constexpr int64_t M = 8;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2;
        constexpr int64_t group_size = M / G;
        constexpr size_t nelems = M * N;

        std::vector<float> scales
                = {0.25f, 0.5f, 0.75f, 1.0f, 0.5f, 1.0f, 1.5f, 2.0f};
        std::vector<int32_t> zero_points = {0, 5, -5, 10, -10, 0, 5, 15};

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 0.5f, 1.0f,
                1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Groups: G=", G, " groups of ", group_size, " rows each");
        log_info("Per-group dims: {", G, ", ", N, "} = ", G * N,
                " total scale/zp values");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {G, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {G, N};

        log_info("Granularity: per-group (dims={", G, ", ", N, "})");

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_idx = i / group_size;
                size_t scale_zp_idx = group_idx * N + j;
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32[idx] / scale_g) + zp_g);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "] (group ",
                            group_idx, "): expected ", expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_g, ", zp=", zp_g, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Per-Group quantization test PASSED!");
        } else {
            log_error("FP32 Per-Group quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_per_channel_row_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Per-Channel-Row Quantization");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-channel-row: different scale and zero_point per row
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        std::vector<float> input_f32 = {
                -2.0f, -1.5f, -1.0f, -0.5f, // Row 0: scale=0.25, zp=0
                0.0f, 0.5f, 1.0f, 1.5f, // Row 1: scale=0.5, zp=10
                2.0f, 2.5f, 3.0f, 3.5f, // Row 2: scale=0.75, zp=-10
                4.0f, 4.5f, 5.0f, 5.5f // Row 3: scale=1.0, zp=5
        };

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel-row scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel-row zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row

        log_info("Granularity: per-channel-row (scale.dims={", M,
                ",1}, zero_point.dims={", M, ",1})");

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_i = scales[i];
                int32_t zp_i = zero_points[i];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32[idx] / scale_i) + zp_i);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_i, ", zp=", zp_i, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Per-Channel-Row quantization test PASSED!");
        } else {
            log_error("FP32 Per-Channel-Row quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_per_group_col_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Per-Group-Col Quantization");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 8;
        constexpr int64_t G = 2;
        constexpr int64_t group_size = N / G;
        constexpr size_t nelems = M * N;

        // Per-group-col: M*G values
        std::vector<float> scales = {
                0.25f, 0.5f, // Row 0
                0.5f, 1.0f, // Row 1
                0.75f, 1.5f, // Row 2
                1.0f, 2.0f // Row 3
        };
        std::vector<int32_t> zero_points = {
                0, 5, // Row 0
                -5, 10, // Row 1
                5, -10, // Row 2
                10, 0 // Row 3
        };

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.5f, 1.0f,
                1.5f, 2.0f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f,
                2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f, 4.0f, 4.5f,
                5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Column groups: G=", G, " groups of ", group_size,
                " columns each");
        log_info("Per-group-col dims: {", M, ", ", G, "} = ", M * G,
                " total scale/zp values");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, G}; // per-group-col
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, G}; // per-group-col

        log_info("Granularity: per-group-col (dims={", M, ", ", G, "})");

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_col_idx = j / group_size;
                size_t scale_zp_idx = i * G + group_col_idx;
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32[idx] / scale_g) + zp_g);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "] (col_group ",
                            group_col_idx, "): expected ", expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale_g, ", zp=", zp_g, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Per-Group-Col quantization test PASSED!");
        } else {
            log_error("FP32 Per-Group-Col quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_mixed_granularity_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Mixed Granularity");
        log_info("(Per-Tensor Scale + Per-Channel Zero-Point)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        float scale = 0.5f;
        std::vector<int32_t> zero_points = {0, 5, -5, 10};

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-tensor scale: ", scale);
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, N};

        log_info(
                "Granularity: mixed (scale.dims={1,1} per-tensor, "
                "zero_point.dims={1,",
                N, "} per-channel)");

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int32_t zp_j = zero_points[j];
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32[idx] / scale) + zp_j);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale, ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Mixed Granularity quantization test PASSED!");
        } else {
            log_error("FP32 Mixed Granularity quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_mixed_row_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Mixed Row/Group Granularity");
        log_info("  Scale: per-channel-row {M, 1}");
        log_info("  Zero-point: per-group-row {G, N}");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // Number of row groups
        constexpr int64_t group_size = M / G; // 2 rows per group
        constexpr size_t nelems = M * N;

        // Per-channel-row scale: M values (one per row)
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f}; // M=4 scales

        // Per-group-row zero-point: G*N values
        std::vector<int32_t> zero_points
                = {// Group 0: 4 values (one per column)
                        0, 5, 10, 15,
                        // Group 1: 4 values (one per column)
                        -10, -5, 0, 5};

        // Create FP32 input data
        std::vector<float> input_f32 = {// Row 0 (scale=0.25, group 0 zps)
                1.0f, 2.0f, 3.0f, 4.0f,
                // Row 1 (scale=0.5, group 0 zps)
                -1.0f, 0.0f, 1.0f, 2.0f,
                // Row 2 (scale=0.75, group 1 zps)
                3.0f, 6.0f, 9.0f, 12.0f,
                // Row 3 (scale=1.0, group 1 zps)
                -5.0f, -2.5f, 0.0f, 2.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Scale dims: [", M, ", 1] (per-channel-row)");
        log_info("Zero-point dims: [", G, ", ", N, "] (per-group-row)");

        // Output buffer
        std::vector<int8_t> output_int8(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-channel-row scale: dims = {M, 1}
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {M, 1};

        // Per-group-row zero-point: dims = {G, N}
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {G, N};

        // Execute reorder
        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        log_info("Verification:");
        bool all_correct = true;
        for (int64_t row = 0; row < M; ++row) {
            float scale = scales[row];
            int64_t group_idx = row / group_size;
            for (int64_t col = 0; col < N; ++col) {
                size_t idx = row * N + col;
                size_t zp_idx = group_idx * N + col;
                int32_t zp = zero_points[zp_idx];

                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(input_f32[idx] / scale) + zp);
                expected = std::max(-128, std::min(127, expected));

                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", row, ", ", col, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]),
                            " (scale=", scale, ", zp=", zp, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Mixed Row/Group quantization test PASSED!");
        } else {
            log_error("FP32 Mixed Row/Group quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_batched_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 Batched with Shared Scale/ZP");
        log_info("========================================");

        constexpr int64_t batch = 4;
        constexpr int64_t M = 2;
        constexpr int64_t N = 4;
        constexpr size_t nelems = batch * M * N;

        float scale = 0.5f;
        int32_t zero_point = 0;

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f,
                -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f,
                4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f};

        log_info("Input shape: [", batch, ", ", M, ", ", N, "] = ", nelems,
                " elements");
        log_info("Single scale=", scale, " and zero_point=", zero_point,
                " for ALL batches");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {batch, M, N};
        params.dst_shape = std::vector<int64_t> {batch, M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1, 1};

        log_info("Granularity: per-tensor (dims={1,1,1}, shared across all ",
                batch, " batches)");

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t j = 0; j < N; ++j) {
                    size_t idx = b * (M * N) + i * N + j;
                    int32_t expected = static_cast<int32_t>(
                            std::nearbyint(input_f32[idx] / scale)
                            + zero_point);
                    expected = std::max(-128, std::min(127, expected));
                    if (output_int8[idx] != static_cast<int8_t>(expected)) {
                        log_error("Mismatch at [batch=", b, ", ", i, ", ", j,
                                "]: expected ", expected, ", got ",
                                static_cast<int>(output_int8[idx]));
                        all_correct = false;
                    }
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Batched quantization test PASSED!");
            log_info("Successfully applied single scale/zp to all ", batch,
                    " batches");
        } else {
            log_error("FP32 Batched quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// FP32 Dequantization Tests (INT8 -> FP32)
//==============================================================================

int run_lowoha_reorder_s8_to_f32_per_tensor_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Tensor Dequantization (S8->FP32)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        float scale = 0.5f;
        int32_t zero_point = 0;

        std::vector<int8_t> input_int8
                = {-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1};

        log_info(
                "Granularity: per-tensor (scale.dims={1,1}, "
                "zero_point.dims={1,1})");
        log_info("scale=", scale, ", zero_point=", zero_point);
        log_info("Formula: f32_val = (int8_val - zero_point) * scale");

        status_t status
                = reorder_direct(input_int8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float expected
                    = (static_cast<float>(input_int8[i]) - zero_point) * scale;
            if (std::abs(output_f32[i] - expected) > 0.0001f) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", output_f32[i]);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("Per-Tensor dequantization (S8->FP32) test PASSED!");
        } else {
            log_error("Per-Tensor dequantization (S8->FP32) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_s8_to_f32_per_channel_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Channel Dequantization (S8->FP32)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        std::vector<int8_t> input_int8
                = {-8, -3, 0, 5, 0, 1, -2, 6, 4, 5, 4, 7, 8, 15, 10, 10};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, N};

        log_info("Granularity: per-channel (scale.dims={1,", N,
                "}, zero_point.dims={1,", N, "})");

        status_t status
                = reorder_direct(input_int8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_j = scales[j];
                int32_t zp_j = zero_points[j];
                float expected = (static_cast<float>(input_int8[idx]) - zp_j)
                        * scale_j;
                if (std::abs(output_f32[idx] - expected) > 0.0001f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", output_f32[idx],
                            " (scale=", scale_j, ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Channel dequantization (S8->FP32) test PASSED!");
        } else {
            log_error("Per-Channel dequantization (S8->FP32) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_s8_to_f32_per_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Group Dequantization (S8->FP32)");
        log_info("========================================");

        constexpr int64_t M = 8;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2;
        constexpr int64_t group_size = M / G;
        constexpr size_t nelems = M * N;

        std::vector<float> scales
                = {0.25f, 0.5f, 0.75f, 1.0f, 0.5f, 1.0f, 1.5f, 2.0f};
        std::vector<int32_t> zero_points = {0, 5, -5, 10, -10, 0, 5, 15};

        std::vector<int8_t> input_int8
                = {-4, -3, -2, -1, 4, 5, 6, 7, 2, 3, 4, 5, 1, 2, 3, 4, 10, 11,
                        12, 13, 14, 15, 16, 17, 13, 14, 15, 16, 12, 13, 14, 15};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Groups: G=", G, " groups of ", group_size, " rows each");
        log_info("Per-group dims: {", G, ", ", N, "} = ", G * N,
                " total scale/zp values");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {G, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {G, N};

        log_info("Granularity: per-group (dims={", G, ", ", N, "})");

        status_t status
                = reorder_direct(input_int8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_idx = i / group_size;
                size_t scale_zp_idx = group_idx * N + j;
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                float expected = (static_cast<float>(input_int8[idx]) - zp_g)
                        * scale_g;
                if (std::abs(output_f32[idx] - expected) > 0.0001f) {
                    log_error("Mismatch at [", i, ",", j, "] (group ",
                            group_idx, "): expected ", expected, ", got ",
                            output_f32[idx], " (scale=", scale_g, ", zp=", zp_g,
                            ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Group dequantization (S8->FP32) test PASSED!");
        } else {
            log_error("Per-Group dequantization (S8->FP32) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_s8_to_f32_per_channel_row_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Channel-Row Dequantization (S8->FP32)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        std::vector<int8_t> input_int8
                = {-8, -6, -4, -2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel-row scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel-row zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, 1}; // per-channel-row

        log_info("Granularity: per-channel-row (scale.dims={", M,
                ",1}, zero_point.dims={", M, ",1})");

        status_t status
                = reorder_direct(input_int8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_i = scales[i];
                int32_t zp_i = zero_points[i];
                float expected = (static_cast<float>(input_int8[idx]) - zp_i)
                        * scale_i;
                if (std::abs(output_f32[idx] - expected) > 0.0001f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", output_f32[idx],
                            " (scale=", scale_i, ", zp=", zp_i, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Channel-Row dequantization (S8->FP32) test PASSED!");
        } else {
            log_error("Per-Channel-Row dequantization (S8->FP32) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_s8_to_f32_per_group_col_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Per-Group-Col Dequantization (S8->FP32)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 8;
        constexpr int64_t G = 2;
        constexpr int64_t group_size = N / G;
        constexpr size_t nelems = M * N;

        std::vector<float> scales
                = {0.25f, 0.5f, 0.5f, 1.0f, 0.75f, 1.5f, 1.0f, 2.0f};
        std::vector<int32_t> zero_points = {0, 5, -5, 10, 5, -10, 10, 0};

        std::vector<int8_t> input_int8
                = {-8, -6, -4, -2, 4, 6, 8, 10, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5,
                        6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 16, 17, 18, 19};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Column groups: G=", G, " groups of ", group_size,
                " columns each");
        log_info("Per-group-col dims: {", M, ", ", G, "} = ", M * G,
                " total scale/zp values");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims
                = std::vector<int64_t> {M, G}; // per-group-col
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims
                = std::vector<int64_t> {M, G}; // per-group-col

        log_info("Granularity: per-group-col (dims={", M, ", ", G, "})");

        status_t status
                = reorder_direct(input_int8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_col_idx = j / group_size;
                size_t scale_zp_idx = i * G + group_col_idx;
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                float expected = (static_cast<float>(input_int8[idx]) - zp_g)
                        * scale_g;
                if (std::abs(output_f32[idx] - expected) > 0.0001f) {
                    log_error("Mismatch at [", i, ",", j, "] (col_group ",
                            group_col_idx, "): expected ", expected, ", got ",
                            output_f32[idx], " (scale=", scale_g, ", zp=", zp_g,
                            ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Per-Group-Col dequantization (S8->FP32) test PASSED!");
        } else {
            log_error("Per-Group-Col dequantization (S8->FP32) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_s8_to_f32_mixed_granularity_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Mixed Granularity Dequantization (S8->FP32)");
        log_info("(Per-Tensor Scale + Per-Channel Zero-Point)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        float scale = 0.5f;
        std::vector<int32_t> zero_points = {0, 5, -5, 10};

        std::vector<int8_t> input_int8
                = {-4, 2, -7, 9, 0, 6, -3, 13, 4, 10, 1, 17, 8, 14, 5, 21};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-tensor scale: ", scale);
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, N};

        log_info(
                "Granularity: mixed (scale.dims={1,1} per-tensor, "
                "zero_point.dims={1,",
                N, "} per-channel)");

        status_t status
                = reorder_direct(input_int8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int32_t zp_j = zero_points[j];
                float expected
                        = (static_cast<float>(input_int8[idx]) - zp_j) * scale;
                if (std::abs(output_f32[idx] - expected) > 0.0001f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", output_f32[idx],
                            " (scale=", scale, ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info(
                    "Mixed Granularity dequantization (S8->FP32) test PASSED!");
        } else {
            log_error(
                    "Mixed Granularity dequantization (S8->FP32) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_s8_to_f32_mixed_row_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: S8 to FP32 Mixed Row/Group");
        log_info("  Scale: per-channel-row {M, 1}");
        log_info("  Zero-point: per-group-row {G, N}");
        log_info("========================================");

        // Test parameters: 2D matrix [M=4, N=4]
        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // Number of row groups
        constexpr int64_t group_size = M / G; // 2 rows per group
        constexpr size_t nelems = M * N;

        // Per-channel-row scale: M values (one per row)
        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f}; // M=4 scales

        // Per-group-row zero-point: G*N values
        std::vector<int32_t> zero_points
                = {// Group 0: 4 values (one per column)
                        0, 5, 10, 15,
                        // Group 1: 4 values (one per column)
                        -10, -5, 0, 5};

        // Create S8 input data (quantized values)
        std::vector<int8_t> input_s8 = {// Row 0
                4, 13, 22, 31,
                // Row 1
                3, 5, 12, 19,
                // Row 2
                -6, 3, 12, 21,
                // Row 3
                -15, -8, 0, 8};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Scale dims: [", M, ", 1] (per-channel-row)");
        log_info("Zero-point dims: [", G, ", ", N, "] (per-group-row)");

        // Output buffer
        std::vector<float> output_f32(nelems, 0);

        // Setup LOWOHA reorder parameters
        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};

        // Per-channel-row scale: dims = {M, 1}
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {M, 1};

        // Per-group-row zero-point: dims = {G, N}
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {G, N};

        // Execute reorder
        status_t status
                = reorder_direct(input_s8.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify results
        // Dequant formula: output = (input - zp) * scale
        log_info("Verification:");
        bool all_correct = true;
        constexpr float tolerance = 1e-5f;
        for (int64_t row = 0; row < M; ++row) {
            float scale = scales[row];
            int64_t group_idx = row / group_size;
            for (int64_t col = 0; col < N; ++col) {
                size_t idx = row * N + col;
                size_t zp_idx = group_idx * N + col;
                int32_t zp = zero_points[zp_idx];

                float expected
                        = (static_cast<float>(input_s8[idx]) - zp) * scale;
                float actual = output_f32[idx];

                if (std::abs(actual - expected) > tolerance) {
                    log_error("Mismatch at [", row, ", ", col, "]: expected ",
                            expected, ", got ", actual, " (scale=", scale,
                            ", zp=", zp, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 Mixed Row/Group dequantization test PASSED!");
        } else {
            log_error("FP32 Mixed Row/Group dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// FP32 Strided Memory Layout Tests
//==============================================================================

int run_lowoha_reorder_f32_to_s8_strided_2d_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Strided 2D Matrix (FP32->S8)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr int64_t src_row_stride = 8;
        constexpr int64_t src_col_stride = 2;
        constexpr size_t nelems = M * N;

        float scale = 0.5f;
        int32_t zero_point = 0;

        // Source data in strided layout (4x8 matrix, we extract columns 0,2,4,6)
        std::vector<float> src_f32_full = {-2.0f, 99.0f, -1.5f, 99.0f, -1.0f,
                99.0f, -0.5f, 99.0f, 0.0f, 99.0f, 0.5f, 99.0f, 1.0f, 99.0f,
                1.5f, 99.0f, 2.0f, 99.0f, 2.5f, 99.0f, 3.0f, 99.0f, 3.5f, 99.0f,
                4.0f, 99.0f, 4.5f, 99.0f, 5.0f, 99.0f, 5.5f, 99.0f};

        std::vector<float> expected_f32
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Source layout: [4, 8] (contiguous)");
        log_info("Logical shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Strides: [", src_row_stride, ", ", src_col_stride,
                "] (extract every 2nd column)");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.src_strides
                = std::vector<int64_t> {src_row_stride, src_col_stride};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1};

        log_info("scale=", scale, ", zero_point=", zero_point);

        status_t status = reorder_direct(
                src_f32_full.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(expected_f32[idx] / scale) + zero_point);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]));
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Strided 2D quantization (FP32->S8) test PASSED!");
            log_info("Successfully read strided data [stride_M=",
                    src_row_stride, ", stride_N=", src_col_stride, "]");
        } else {
            log_error("Strided 2D quantization (FP32->S8) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_strided_3d_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Strided 3D Batched Matrix (FP32->S8)");
        log_info("========================================");

        constexpr int64_t batch = 2;
        constexpr int64_t M = 2;
        constexpr int64_t N = 3;
        constexpr int64_t src_batch_stride = 32;
        constexpr int64_t src_row_stride = 4;
        constexpr int64_t src_col_stride = 1;
        constexpr size_t nelems = batch * M * N;
        constexpr size_t src_total_size = 64;

        float scale = 0.25f;
        int32_t zero_point = 5;

        std::vector<float> src_f32_full(src_total_size);
        for (size_t i = 0; i < src_total_size; ++i) {
            src_f32_full[i] = static_cast<float>(i) * 0.1f;
        }

        std::vector<float> expected_f32 = {0.0f, 0.1f, 0.2f, 0.4f, 0.5f, 0.6f,
                3.2f, 3.3f, 3.4f, 3.6f, 3.7f, 3.8f};

        log_info("Source layout: [4, 4, 4] (contiguous, 64 elements)");
        log_info("Logical shape: [", batch, ", ", M, ", ", N, "] = ", nelems,
                " elements");
        log_info("Strides: [", src_batch_stride, ", ", src_row_stride, ", ",
                src_col_stride, "]");
        log_info("(Extracting batches 0,2 skipping 1,3; rows 0-1; cols 0-2)");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {batch, M, N};
        params.dst_shape = std::vector<int64_t> {batch, M, N};
        params.src_strides = std::vector<int64_t> {
                src_batch_stride, src_row_stride, src_col_stride};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1, 1};

        log_info("scale=", scale, ", zero_point=", zero_point);

        status_t status = reorder_direct(
                src_f32_full.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t j = 0; j < N; ++j) {
                    size_t idx = b * (M * N) + i * N + j;
                    int32_t expected = static_cast<int32_t>(
                            std::nearbyint(expected_f32[idx] / scale)
                            + zero_point);
                    expected = std::max(-128, std::min(127, expected));
                    if (output_int8[idx] != static_cast<int8_t>(expected)) {
                        log_error("Mismatch at [batch=", b, ", ", i, ", ", j,
                                "]: expected ", expected, ", got ",
                                static_cast<int>(output_int8[idx]),
                                " (input=", expected_f32[idx], ")");
                        all_correct = false;
                    }
                }
            }
        }

        if (all_correct) {
            log_info("Strided 3D quantization (FP32->S8) test PASSED!");
            log_info("Successfully read strided data [stride_batch=",
                    src_batch_stride, ", stride_M=", src_row_stride,
                    ", stride_N=", src_col_stride, "]");
        } else {
            log_error("Strided 3D quantization (FP32->S8) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_s8_strided_row_padding_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: Row-Padded Matrix (FP32->S8)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 6;
        constexpr int64_t padded_row_size = 8;
        constexpr int64_t stride_M = padded_row_size;
        constexpr int64_t stride_N = 1;
        constexpr size_t logical_nelems = M * N;
        constexpr size_t physical_size = M * padded_row_size;

        float scale = 0.5f;
        int32_t zero_point = 0;

        std::vector<float> src_f32_physical(physical_size);
        std::vector<float> expected_f32(logical_nelems);

        log_info("Logical shape: [M=", M, ", N=", N, "] = ", logical_nelems,
                " elements");
        log_info("Physical layout: [", M, " rows x ", padded_row_size,
                " cols] = ", physical_size, " elements");
        log_info("Strides: [", stride_M, ", ", stride_N,
                "] (row padding for alignment)");

        float val = 0.0f;
        size_t expected_idx = 0;
        for (int64_t row = 0; row < M; ++row) {
            for (int64_t col = 0; col < padded_row_size; ++col) {
                size_t physical_idx = row * padded_row_size + col;
                if (col < N) {
                    src_f32_physical[physical_idx] = val;
                    expected_f32[expected_idx++] = val;
                    val += 1.0f;
                } else {
                    src_f32_physical[physical_idx] = 99.0f;
                }
            }
        }

        std::vector<int8_t> output_int8(logical_nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.src_strides = std::vector<int64_t> {stride_M, stride_N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1};

        log_info("Quantization: scale=", scale, ", zero_point=", zero_point);

        status_t status = reorder_direct(
                src_f32_physical.data(), output_int8.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int32_t expected = static_cast<int32_t>(
                        std::nearbyint(expected_f32[idx] / scale) + zero_point);
                expected = std::max(-128, std::min(127, expected));
                if (output_int8[idx] != static_cast<int8_t>(expected)) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ",
                            static_cast<int>(output_int8[idx]));
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("Row-Padded strided quantization (FP32->S8) test PASSED!");
            log_info("Successfully extracted [", M, "x", N,
                    "] logical matrix from [", M, "x", padded_row_size,
                    "] physical layout");
            log_info("Output is contiguous: ", logical_nelems,
                    " elements without padding");
        } else {
            log_error(
                    "Row-Padded strided quantization (FP32->S8) test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// FP32 <-> BF16 Conversion Tests (with optional scale/zero-point)
//==============================================================================

int run_lowoha_reorder_f32_to_bf16_simple_test() {
    try {
        log_info("========================================");
        log_info(
                "LOWOHA Reorder: FP32 to BF16 Simple Conversion (No Scale/ZP)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("No scale/zero-point - simple type conversion");

        std::vector<uint16_t> output_bf16(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        // No scale/zp - leave as nullptr for simple type conversion

        status_t status
                = reorder_direct(input_f32.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        // Verify by converting back to f32 and comparing
        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            // Convert bf16 back to float for comparison
            uint32_t bits = static_cast<uint32_t>(output_bf16[i]) << 16;
            float result;
            std::memcpy(&result, &bits, sizeof(result));

            // BF16 has limited precision, allow small error
            float expected = input_f32[i];
            float rel_error = std::abs(result - expected)
                    / (std::abs(expected) + 1e-6f);
            if (rel_error > 0.01f) { // Allow 1% relative error for bf16
                log_error("Mismatch at index ", i, ": expected ~", expected,
                        ", got ", result);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("FP32 to BF16 simple conversion test PASSED!");
        } else {
            log_error("FP32 to BF16 simple conversion test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_bf16_with_scale_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 to BF16 with Scale/Zero-Point");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        float scale = 0.5f;
        int32_t zero_point = 2;

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Formula: bf16_val = bf16(f32_val / scale + zero_point)");
        log_info("scale=", scale, ", zero_point=", zero_point);

        std::vector<uint16_t> output_bf16(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1};

        status_t status
                = reorder_direct(input_f32.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            // Expected: bf16(f32_val / scale + zp)
            float expected_f32
                    = input_f32[i] / scale + static_cast<float>(zero_point);

            // Convert output bf16 back to float
            uint32_t bits = static_cast<uint32_t>(output_bf16[i]) << 16;
            float result;
            std::memcpy(&result, &bits, sizeof(result));

            float rel_error = std::abs(result - expected_f32)
                    / (std::abs(expected_f32) + 1e-6f);
            if (rel_error > 0.01f) {
                log_error("Mismatch at index ", i, ": expected ~", expected_f32,
                        ", got ", result);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("FP32 to BF16 with scale/zp test PASSED!");
        } else {
            log_error("FP32 to BF16 with scale/zp test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_bf16_to_f32_simple_test() {
    try {
        log_info("========================================");
        log_info(
                "LOWOHA Reorder: BF16 to FP32 Simple Conversion (No Scale/ZP)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Create BF16 values from known floats
        std::vector<float> reference_f32
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            // Convert f32 to bf16
            uint32_t bits;
            std::memcpy(&bits, &reference_f32[i], sizeof(bits));
            input_bf16[i] = static_cast<uint16_t>(
                    (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
        }

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("No scale/zero-point - simple type conversion");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        // No scale/zp - leave as nullptr for simple type conversion

        status_t status
                = reorder_direct(input_bf16.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float rel_error = std::abs(output_f32[i] - reference_f32[i])
                    / (std::abs(reference_f32[i]) + 1e-6f);
            if (rel_error > 0.01f) {
                log_error("Mismatch at index ", i, ": expected ~",
                        reference_f32[i], ", got ", output_f32[i]);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("BF16 to FP32 simple conversion test PASSED!");
        } else {
            log_error("BF16 to FP32 simple conversion test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_bf16_to_f32_with_scale_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: BF16 to FP32 with Scale/Zero-Point");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        float scale = 0.5f;
        int32_t zero_point = 2;

        // Create BF16 values
        std::vector<float> bf16_as_f32
                = {-2.0f, 0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f, -1.0f,
                        1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            uint32_t bits;
            std::memcpy(&bits, &bf16_as_f32[i], sizeof(bits));
            input_bf16[i] = static_cast<uint16_t>(
                    (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
        }

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Formula: f32_val = (bf16_as_f32 - zero_point) * scale");
        log_info("scale=", scale, ", zero_point=", zero_point);

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1};

        status_t status
                = reorder_direct(input_bf16.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            // Expected: (bf16_val - zp) * scale
            float expected
                    = (bf16_as_f32[i] - static_cast<float>(zero_point)) * scale;
            float rel_error = std::abs(output_f32[i] - expected)
                    / (std::abs(expected) + 1e-6f);
            if (rel_error > 0.01f) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", output_f32[i]);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("BF16 to FP32 with scale/zp test PASSED!");
        } else {
            log_error("BF16 to FP32 with scale/zp test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_bf16_per_channel_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 to BF16 Per-Channel Conversion");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 1, 2, 3};

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<uint16_t> output_bf16(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, N};

        status_t status
                = reorder_direct(input_f32.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_j = scales[j];
                int32_t zp_j = zero_points[j];
                float expected_f32
                        = input_f32[idx] / scale_j + static_cast<float>(zp_j);

                uint32_t bits = static_cast<uint32_t>(output_bf16[idx]) << 16;
                float result;
                std::memcpy(&result, &bits, sizeof(result));

                float rel_error = std::abs(result - expected_f32)
                        / (std::abs(expected_f32) + 1e-6f);
                if (rel_error > 0.02f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ~",
                            expected_f32, ", got ", result, " (scale=", scale_j,
                            ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 to BF16 per-channel conversion test PASSED!");
        } else {
            log_error("FP32 to BF16 per-channel conversion test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_bf16_per_group_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 to BF16 Per-Group Conversion");
        log_info("========================================");

        constexpr int64_t M = 8;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2;
        constexpr int64_t group_size = M / G;
        constexpr size_t nelems = M * N;

        std::vector<float> scales
                = {0.25f, 0.5f, 0.75f, 1.0f, 0.5f, 1.0f, 1.5f, 2.0f};
        std::vector<int32_t> zero_points = {0, 1, -1, 2, -2, 0, 1, 3};

        std::vector<float> input_f32 = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f,
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 0.5f, 1.0f,
                1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};

        log_info("Input shape: [M=", M, ", N=", N, "] = ", nelems, " elements");
        log_info("Groups: G=", G, " groups of ", group_size, " rows each");

        std::vector<uint16_t> output_bf16(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {G, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {G, N};

        status_t status
                = reorder_direct(input_f32.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                int64_t group_idx = i / group_size;
                size_t scale_zp_idx = group_idx * N + j;
                float scale_g = scales[scale_zp_idx];
                int32_t zp_g = zero_points[scale_zp_idx];
                float expected_f32
                        = input_f32[idx] / scale_g + static_cast<float>(zp_g);

                uint32_t bits = static_cast<uint32_t>(output_bf16[idx]) << 16;
                float result;
                std::memcpy(&result, &bits, sizeof(result));

                float rel_error = std::abs(result - expected_f32)
                        / (std::abs(expected_f32) + 1e-6f);
                if (rel_error > 0.02f) {
                    log_error("Mismatch at [", i, ",", j, "] (group ",
                            group_idx, "): expected ~", expected_f32, ", got ",
                            result, " (scale=", scale_g, ", zp=", zp_g, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 to BF16 per-group conversion test PASSED!");
        } else {
            log_error("FP32 to BF16 per-group conversion test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_bf16_to_f32_per_channel_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: BF16 to FP32 Per-Channel Conversion");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<int32_t> zero_points = {0, 2, -2, 4};

        // Create BF16 input values
        std::vector<float> bf16_as_f32 = {-4.0f, 6.0f, -2.0f, 8.0f, 0.0f, 4.0f,
                2.0f, 7.0f, 4.0f, 5.0f, 4.0f, 10.0f, 8.0f, 10.0f, 6.0f, 12.0f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            uint32_t bits;
            std::memcpy(&bits, &bf16_as_f32[i], sizeof(bits));
            input_bf16[i] = static_cast<uint16_t>(
                    (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
        }

        log_info("Input shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Per-channel scales: [", scales[0], ", ", scales[1], ", ",
                scales[2], ", ", scales[3], "]");
        log_info("Per-channel zero_points: [", zero_points[0], ", ",
                zero_points[1], ", ", zero_points[2], ", ", zero_points[3],
                "]");

        std::vector<float> output_f32(nelems, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::f32;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.quant_params.scale.buff = scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, N};

        status_t status
                = reorder_direct(input_bf16.data(), output_f32.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float scale_j = scales[j];
                int32_t zp_j = zero_points[j];
                float expected = (bf16_as_f32[idx] - static_cast<float>(zp_j))
                        * scale_j;

                float rel_error = std::abs(output_f32[idx] - expected)
                        / (std::abs(expected) + 1e-6f);
                if (rel_error > 0.02f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", output_f32[idx],
                            " (scale=", scale_j, ", zp=", zp_j, ")");
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("BF16 to FP32 per-channel conversion test PASSED!");
        } else {
            log_error("BF16 to FP32 per-channel conversion test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_bf16_strided_2d_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 to BF16 Strided 2D (Simple Conversion)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr int64_t src_row_stride = 8;
        constexpr int64_t src_col_stride = 2;
        constexpr size_t nelems = M * N;

        // Source data in strided layout (4x8 matrix, we extract columns 0,2,4,6)
        std::vector<float> src_f32_full = {-2.0f, 99.0f, -1.5f, 99.0f, -1.0f,
                99.0f, -0.5f, 99.0f, 0.0f, 99.0f, 0.5f, 99.0f, 1.0f, 99.0f,
                1.5f, 99.0f, 2.0f, 99.0f, 2.5f, 99.0f, 3.0f, 99.0f, 3.5f, 99.0f,
                4.0f, 99.0f, 4.5f, 99.0f, 5.0f, 99.0f, 5.5f, 99.0f};

        std::vector<float> expected_f32
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Source layout: [4, 8] (contiguous)");
        log_info("Logical shape: [", M, ", ", N, "] = ", nelems, " elements");
        log_info("Strides: [", src_row_stride, ", ", src_col_stride,
                "] (extract every 2nd column)");
        log_info("No scale/zp - simple type conversion");

        std::vector<uint16_t> output_bf16(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {M, N};
        params.dst_shape = std::vector<int64_t> {M, N};
        params.src_strides
                = std::vector<int64_t> {src_row_stride, src_col_stride};
        // No scale/zp - simple type conversion

        status_t status = reorder_direct(
                src_f32_full.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;

                uint32_t bits = static_cast<uint32_t>(output_bf16[idx]) << 16;
                float result;
                std::memcpy(&result, &bits, sizeof(result));

                float rel_error = std::abs(result - expected_f32[idx])
                        / (std::abs(expected_f32[idx]) + 1e-6f);
                if (rel_error > 0.01f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ~",
                            expected_f32[idx], ", got ", result);
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("FP32 to BF16 strided 2D conversion test PASSED!");
        } else {
            log_error("FP32 to BF16 strided 2D conversion test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

int run_lowoha_reorder_f32_to_bf16_batched_test() {
    try {
        log_info("========================================");
        log_info("LOWOHA Reorder: FP32 to BF16 Batched 3D with Scale/ZP");
        log_info("========================================");

        constexpr int64_t batch = 2;
        constexpr int64_t M = 2;
        constexpr int64_t N = 4;
        constexpr size_t nelems = batch * M * N;

        float scale = 0.5f;
        int32_t zero_point = 1;

        std::vector<float> input_f32 = {// Batch 0
                -2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f,
                // Batch 1
                2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        log_info("Input shape: [", batch, ", ", M, ", ", N, "] = ", nelems,
                " elements");
        log_info("Per-tensor scale=", scale, ", zero_point=", zero_point);

        std::vector<uint16_t> output_bf16(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = std::vector<int64_t> {batch, M, N};
        params.dst_shape = std::vector<int64_t> {batch, M, N};
        params.quant_params.scale.buff = &scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = std::vector<int64_t> {1, 1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = std::vector<int64_t> {1, 1, 1};

        status_t status
                = reorder_direct(input_f32.data(), output_bf16.data(), params);

        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            float expected_f32
                    = input_f32[i] / scale + static_cast<float>(zero_point);

            uint32_t bits = static_cast<uint32_t>(output_bf16[i]) << 16;
            float result;
            std::memcpy(&result, &bits, sizeof(result));

            float rel_error = std::abs(result - expected_f32)
                    / (std::abs(expected_f32) + 1e-6f);
            if (rel_error > 0.02f) {
                log_error("Mismatch at index ", i, ": expected ~", expected_f32,
                        ", got ", result);
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("FP32 to BF16 batched 3D conversion test PASSED!");
        } else {
            log_error("FP32 to BF16 batched 3D conversion test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }

    return OK;
}

//==============================================================================
// Dynamic Quantization Examples
//
// Validation Strategy: Quantize -> Dequantize -> Compare with original
// If dequantized values are close to original, quantization is correct.
//
// Symmetric (s8): scale = max(abs(A)) / 127, zp = 0
//   Quantize:   Q = round(A / scale)
//   Dequantize: A' = Q * scale
//
// Asymmetric (u8): scale = (max - min) / 255, zp = round(-min / scale)
//   Quantize:   Q = round(A / scale) + zp
//   Dequantize: A' = (Q - zp) * scale
//==============================================================================

//------------------------------------------------------------------------------
// Direct native BF16 -> S8 per-token dynamic quantization kernel
//------------------------------------------------------------------------------
int run_lowoha_dynamic_per_token_quant_bf16_s8_native_example() {
    try {
        log_info("========================================");
        log_info("Direct Dynamic Quant Kernel: BF16 -> S8 Per-Token");
        log_info("========================================");

        // The direct native entry point intentionally bypasses ISA dispatch.
        // Applications must perform this check before calling it.
        const auto &platform_info = common::zendnnl_platform_info();
        if (!platform_info.get_avx512f_status()
                || !platform_info.get_avx512_bw_vl_status()) {
            log_info("SKIPPED: native kernel requires AVX-512F/BW/VL");
            return OK;
        }

        // N=81 exercises the 64-element loop, 16-element loop, and scalar tail.
        constexpr int64_t M = 4; // Number of tokens (rows)
        constexpr int64_t N = 81; // Elements per token
        constexpr size_t nelems = static_cast<size_t>(M * N);

        std::vector<float> input_f32(nelems);
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (int64_t n = 0; n < N; ++n) {
            input_f32[n] = static_cast<float>(static_cast<int>(n % 17) - 8)
                    * 0.5f; // Mixed finite values
            input_f32[N + n] = 0.0f; // All-zero token
            input_f32[2 * N + n]
                    = static_cast<float>(static_cast<int>(n % 17) - 8) * 1.25f;
            input_f32[3 * N + n] = n % 3 == 0 ? nan : (n % 3 == 1 ? inf : -inf);
        }

        // Put non-finite values in each vectorized block and in the scalar tail.
        input_f32[2 * N] = nan;
        input_f32[2 * N + 16] = inf;
        input_f32[2 * N + 64] = -inf;
        input_f32[2 * N + 80] = nan;

        // BF16 values are passed to the kernel as raw 16-bit bit patterns.
        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i)
            input_bf16[i] = float_to_bf16(input_f32[i]);

        constexpr int8_t output_sentinel = -42;
        std::vector<int8_t> output_s8(nelems, output_sentinel);
        std::vector<float> scales(M, -1.0f);

        // One call computes one scale per token and quantizes the full matrix.
        dynamic_per_token_quant_bf16_s8_native(
                input_bf16.data(), output_s8.data(), scales.data(), M, N);

        bool all_correct = true;
        std::vector<float> expected_scales(M);
        for (int64_t m = 0; m < M; ++m) {
            float absmax = 0.0f;
            for (int64_t n = 0; n < N; ++n) {
                const size_t idx = static_cast<size_t>(m * N + n);
                const float value = bf16_to_float(input_bf16[idx]);
                if (std::isfinite(value))
                    absmax = std::max(absmax, std::abs(value));
            }
            const float expected_scale = std::max(absmax / 127.0f, 1e-10f);
            expected_scales[m] = expected_scale;
            const float scale_tolerance
                    = std::max(1e-12f, expected_scale * 1e-6f);
            if (std::abs(scales[m] - expected_scale) > scale_tolerance) {
                log_error("Unexpected scale for token ", m, ": expected ",
                        expected_scale, ", got ", scales[m]);
                all_correct = false;
            }

            std::ostringstream token_log;
            token_log << "Token " << m << ": scale=" << scales[m]
                      << ", first 8 s8=[";
            for (int64_t n = 0; n < N; ++n) {
                const size_t idx = static_cast<size_t>(m * N + n);
                const float value = bf16_to_float(input_bf16[idx]);
                const int32_t expected = std::isfinite(value)
                        ? static_cast<int32_t>(
                                  std::nearbyint(value / expected_scale))
                        : 0;
                if (static_cast<int32_t>(output_s8[idx]) != expected) {
                    log_error("Unexpected output at [", m, ",", n,
                            "]: expected ", expected, ", got ",
                            static_cast<int32_t>(output_s8[idx]));
                    all_correct = false;
                }

                if (std::isfinite(value)) {
                    const float dequant = static_cast<float>(output_s8[idx])
                            * expected_scale;
                    const float error = std::abs(dequant - value);
                    if (error > expected_scale / 2.0f + 1e-6f) {
                        log_error("Excess dequantization error at [", m, ",", n,
                                "]: ", error);
                        all_correct = false;
                    }
                }

                if (n < 8) {
                    token_log << static_cast<int>(output_s8[idx])
                              << (n == 7 ? "]" : ", ");
                }
            }
            log_info(token_log.str());
        }

        // M=1 takes the kernel's serial fast path. It must match token 0 above.
        std::vector<int8_t> single_output(N, output_sentinel);
        float single_scale = -1.0f;
        dynamic_per_token_quant_bf16_s8_native(
                input_bf16.data(), single_output.data(), &single_scale, 1, N);
        if (std::abs(single_scale - expected_scales[0]) > 1e-7f
                || !std::equal(single_output.begin(), single_output.end(),
                        output_s8.begin())) {
            log_error("M=1 serial-path validation failed");
            all_correct = false;
        }

        if (!all_correct) {
            log_error("Direct per-token dynamic quantization example FAILED!");
            return NOT_OK;
        }
        log_info("Direct per-token dynamic quantization example PASSED!");
    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// BF16 -> S8 Symmetric Dynamic Quantization (Per-Tensor)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_per_tensor_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: BF16 -> S8 Symmetric Per-Tensor");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Input data with mixed positive/negative values
        std::vector<float> input_f32_ref
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        log_info("Source: BF16, Dest: S8 (symmetric)");
        log_info("Shape: [", M, ", ", N, "], Range: [", -2.0f, ", ", 5.5f, "]");

        std::vector<int8_t> output_s8(nelems, 0);
        float computed_scale = 0.0f;

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = &computed_scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1};
        // zp buffer = nullptr for symmetric

        status_t status
                = reorder_direct(input_bf16.data(), output_s8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Computed scale: ", computed_scale, " (zp = 0 implicit)");

        // VALIDATION: Dequantize and compare with original
        // Dequantize: A' = Q * scale (symmetric, zp = 0)
        float max_error = 0.0f;
        for (size_t i = 0; i < nelems; ++i) {
            float dequant = static_cast<float>(output_s8[i]) * computed_scale;
            float original = bf16_to_float(input_bf16[i]);
            float error = std::abs(dequant - original);
            max_error = std::max(max_error, error);
        }

        // Quantization error should be within scale/2 (half a quantization step)
        float tolerance = computed_scale / 2.0f + 0.01f;
        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// BF16 -> S8 Symmetric Dynamic Quantization (Per-Token / Per-Row)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_per_channel_row_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: BF16 -> S8 Symmetric Per-Token (Per-Row)");
        log_info("========================================");

        constexpr int64_t M = 4; // 4 tokens
        constexpr int64_t N = 8;
        constexpr size_t nelems = M * N;

        // Different range per row to test per-token quantization
        std::vector<float> input_f32_ref = {// Row 0: range [-1, 1]
                -1.0f, -0.5f, 0.0f, 0.25f, 0.5f, 0.75f, 0.9f, 1.0f,
                // Row 1: range [-5, 5]
                -5.0f, -3.0f, -1.0f, 0.0f, 1.0f, 3.0f, 4.0f, 5.0f,
                // Row 2: range [0, 10]
                0.0f, 1.0f, 2.0f, 3.5f, 5.0f, 7.0f, 8.5f, 10.0f,
                // Row 3: range [-2, 2]
                -2.0f, -1.5f, -1.0f, -0.5f, 0.5f, 1.0f, 1.5f, 2.0f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        log_info("Source: BF16, Dest: S8 (symmetric per-token)");
        log_info("Shape: [", M, ", ", N, "] (", M, " tokens)");

        std::vector<int8_t> output_s8(nelems, 0);
        std::vector<float> computed_scales(M, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = computed_scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {M, 1}; // Per-row

        status_t status
                = reorder_direct(input_bf16.data(), output_s8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Per-token scales: [", computed_scales[0], ", ",
                computed_scales[1], ", ", computed_scales[2], ", ",
                computed_scales[3], "]");

        // VALIDATION: Dequantize per-row and compare
        float max_error = 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            float scale = computed_scales[m];
            for (int64_t n = 0; n < N; ++n) {
                size_t idx = m * N + n;
                float dequant = static_cast<float>(output_s8[idx]) * scale;
                float original = bf16_to_float(input_bf16[idx]);
                float error = std::abs(dequant - original);
                max_error = std::max(max_error, error);
            }
        }

        // Max scale determines worst case tolerance
        float max_scale = *std::max_element(
                computed_scales.begin(), computed_scales.end());
        float tolerance = max_scale / 2.0f + 0.01f;

        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// F32 -> S8 Symmetric Dynamic Quantization (Per-Column)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_per_channel_col_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: F32 -> S8 Symmetric Per-Column");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Different range per column
        std::vector<float> input_f32 = {
                // Col 0: [-2, 8], Col 1: [-1, 4], Col 2: [0, 6], Col 3: [-4, 2]
                -2.0f, -1.0f, 0.0f, -4.0f, 0.0f, 1.0f, 2.0f, -2.0f, 4.0f, 2.0f,
                4.0f, 0.0f, 8.0f, 4.0f, 6.0f, 2.0f};

        log_info("Source: F32, Dest: S8 (symmetric per-col)");
        log_info("Shape: [", M, ", ", N, "]");

        std::vector<int8_t> output_s8(nelems, 0);
        std::vector<float> computed_scales(N, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = computed_scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, N}; // Per-column

        status_t status
                = reorder_direct(input_f32.data(), output_s8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Per-column scales: [", computed_scales[0], ", ",
                computed_scales[1], ", ", computed_scales[2], ", ",
                computed_scales[3], "]");

        // VALIDATION: Dequantize per-column and compare
        float max_error = 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                size_t idx = m * N + n;
                float scale = computed_scales[n];
                float dequant = static_cast<float>(output_s8[idx]) * scale;
                float error = std::abs(dequant - input_f32[idx]);
                max_error = std::max(max_error, error);
            }
        }

        float max_scale = *std::max_element(
                computed_scales.begin(), computed_scales.end());
        float tolerance = max_scale / 2.0f + 0.01f;

        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// F32 -> S8 Symmetric Dynamic Quantization (Per-Group-Row)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_per_group_row_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: F32 -> S8 Symmetric Per-Group-Row");
        log_info("========================================");

        constexpr int64_t M = 8;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // 2 groups of 4 rows each
        constexpr size_t nelems = M * N;

        // Group 0: smaller range, Group 1: larger range
        std::vector<float> input_f32 = {// Group 0 (rows 0-3)
                -2.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 1.0f,
                2.0f, 3.0f, 1.0f, 2.0f, 3.0f, 4.0f,
                // Group 1 (rows 4-7): larger values
                -8.0f, -4.0f, 0.0f, 4.0f, -6.0f, -2.0f, 2.0f, 6.0f, -4.0f, 0.0f,
                4.0f, 8.0f, -2.0f, 2.0f, 6.0f, 10.0f};

        log_info("Source: F32, Dest: S8 (symmetric per-group)");
        log_info("Shape: [", M, ", ", N, "], Groups: ", G);

        std::vector<int8_t> output_s8(nelems, 0);
        std::vector<float> computed_scales(G * N, 0.0f);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = computed_scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {G, N}; // Per-group-row

        status_t status
                = reorder_direct(input_f32.data(), output_s8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Group 0 scales: [", computed_scales[0], ", ",
                computed_scales[1], ", ", computed_scales[2], ", ",
                computed_scales[3], "]");
        log_info("Group 1 scales: [", computed_scales[4], ", ",
                computed_scales[5], ", ", computed_scales[6], ", ",
                computed_scales[7], "]");

        // VALIDATION: Dequantize per-group and compare
        int64_t group_size = M / G;
        float max_error = 0.0f;
        for (int64_t g = 0; g < G; ++g) {
            for (int64_t m_local = 0; m_local < group_size; ++m_local) {
                int64_t m = g * group_size + m_local;
                for (int64_t n = 0; n < N; ++n) {
                    size_t idx = m * N + n;
                    float scale = computed_scales[g * N + n];
                    float dequant = static_cast<float>(output_s8[idx]) * scale;
                    float error = std::abs(dequant - input_f32[idx]);
                    max_error = std::max(max_error, error);
                }
            }
        }

        float max_scale = *std::max_element(
                computed_scales.begin(), computed_scales.end());
        float tolerance = max_scale / 2.0f + 0.01f;

        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// Compute-Only Mode (dst = nullptr)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_compute_only_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: Compute-Only Mode (dst=nullptr)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;

        std::vector<float> input_f32 = {-3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f,
                3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};

        log_info("Source: F32, Dest: S8 (compute scale only, no quantization)");

        float computed_scale = 0.0f;

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = &computed_scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1};

        // dst = nullptr: only compute scale, don't quantize
        status_t status = reorder_direct(input_f32.data(), nullptr, params);
        if (status != status_t::success) {
            log_error("Compute-only mode failed!");
            return NOT_OK;
        }

        // Expected: scale = max(|-3|, |12|) / 127 = 12/127
        float expected_scale = 12.0f / 127.0f;

        log_info("Computed scale: ", computed_scale);
        log_info("Expected scale: ", expected_scale);

        if (std::abs(computed_scale - expected_scale) < 0.001f) {
            log_info("PASSED! Scale computed correctly without quantization.");
        } else {
            log_error("FAILED! Scale mismatch.");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// F32 -> U8 Asymmetric Dynamic Quantization (Per-Tensor)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_f32_to_u8_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: F32 -> U8 Asymmetric Per-Tensor");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Asymmetric data (not centered around 0)
        std::vector<float> input_f32 = {-4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f,
                2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f};

        log_info("Source: F32, Dest: U8 (asymmetric)");
        log_info("Shape: [", M, ", ", N, "], Range: [-4.0, 11.0]");

        std::vector<uint8_t> output_u8(nelems, 0);
        float computed_scale = 0.0f;
        int32_t computed_zp = 0;

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::u8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = &computed_scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1};

        // MUST provide zp buffer for asymmetric u8
        params.quant_params.zero_point.buff = &computed_zp;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, 1};

        status_t status
                = reorder_direct(input_f32.data(), output_u8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Computed scale: ", computed_scale, ", zp: ", computed_zp);

        // VALIDATION: Dequantize and compare with original
        // Dequantize: A' = (Q - zp) * scale
        float max_error = 0.0f;
        for (size_t i = 0; i < nelems; ++i) {
            float dequant = (static_cast<float>(output_u8[i]) - computed_zp)
                    * computed_scale;
            float error = std::abs(dequant - input_f32[i]);
            max_error = std::max(max_error, error);
        }

        float tolerance = computed_scale / 2.0f + 0.01f;
        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// BF16 -> U8 Asymmetric Dynamic Quantization (Per-Token)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_bf16_to_u8_per_token_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: BF16 -> U8 Asymmetric Per-Token");
        log_info("========================================");

        constexpr int64_t M = 4; // 4 tokens
        constexpr int64_t N = 8;
        constexpr size_t nelems = M * N;

        // Each row has different range (spans negative to positive for proper asymmetric)
        std::vector<float> input_f32_ref = {// Row 0: range [0, 2] - includes 0
                0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 2.0f,
                // Row 1: range [1, 5]
                1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 5.0f,
                // Row 2: range [5, 15]
                5.0f, 6.0f, 7.5f, 9.0f, 10.0f, 12.0f, 13.5f, 15.0f,
                // Row 3: range [-1, 3]
                -1.0f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        log_info("Source: BF16, Dest: U8 (asymmetric per-token)");
        log_info("Shape: [", M, ", ", N, "] (", M, " tokens)");

        std::vector<uint8_t> output_u8(nelems, 0);
        std::vector<float> computed_scales(M, 0.0f);
        std::vector<int32_t> computed_zps(M, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::u8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = computed_scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {M, 1};

        params.quant_params.zero_point.buff = computed_zps.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {M, 1};

        status_t status
                = reorder_direct(input_bf16.data(), output_u8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Per-token scales: [", computed_scales[0], ", ",
                computed_scales[1], ", ", computed_scales[2], ", ",
                computed_scales[3], "]");
        log_info("Per-token zps: [", computed_zps[0], ", ", computed_zps[1],
                ", ", computed_zps[2], ", ", computed_zps[3], "]");

        // VALIDATION: Dequantize per-token and compare
        float max_error = 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            float scale = computed_scales[m];
            int32_t zp = computed_zps[m];
            for (int64_t n = 0; n < N; ++n) {
                size_t idx = m * N + n;
                float dequant
                        = (static_cast<float>(output_u8[idx]) - zp) * scale;
                float original = bf16_to_float(input_bf16[idx]);
                float error = std::abs(dequant - original);
                max_error = std::max(max_error, error);
            }
        }

        float max_scale = *std::max_element(
                computed_scales.begin(), computed_scales.end());
        float tolerance
                = max_scale / 2.0f + 0.05f; // Slightly larger for BF16 rounding

        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// F32 -> U8 Asymmetric Dynamic Quantization (Per-Column)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_f32_to_u8_per_col_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: F32 -> U8 Asymmetric Per-Column");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Each column has different range
        std::vector<float> input_f32 = {
                // Col 0: [0, 3], Col 1: [2, 8], Col 2: [1, 5], Col 3: [0, 10]
                0.0f, 2.0f, 1.0f, 0.0f, 1.0f, 4.0f, 2.0f, 3.0f, 2.0f, 6.0f,
                3.5f, 6.0f, 3.0f, 8.0f, 5.0f, 10.0f};

        log_info("Source: F32, Dest: U8 (asymmetric per-col)");
        log_info("Shape: [", M, ", ", N, "]");

        std::vector<uint8_t> output_u8(nelems, 0);
        std::vector<float> computed_scales(N, 0.0f);
        std::vector<int32_t> computed_zps(N, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::u8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = computed_scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, N};

        params.quant_params.zero_point.buff = computed_zps.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, N};

        status_t status
                = reorder_direct(input_f32.data(), output_u8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Per-col scales: [", computed_scales[0], ", ",
                computed_scales[1], ", ", computed_scales[2], ", ",
                computed_scales[3], "]");
        log_info("Per-col zps: [", computed_zps[0], ", ", computed_zps[1], ", ",
                computed_zps[2], ", ", computed_zps[3], "]");

        // VALIDATION: Dequantize per-column and compare
        float max_error = 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                size_t idx = m * N + n;
                float scale = computed_scales[n];
                int32_t zp = computed_zps[n];
                float dequant
                        = (static_cast<float>(output_u8[idx]) - zp) * scale;
                float error = std::abs(dequant - input_f32[idx]);
                max_error = std::max(max_error, error);
            }
        }

        float max_scale = *std::max_element(
                computed_scales.begin(), computed_scales.end());
        float tolerance = max_scale / 2.0f + 0.01f;

        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// BF16 -> U8 Asymmetric Dynamic Quantization (Per-Group)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_bf16_to_u8_per_group_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: BF16 -> U8 Asymmetric Per-Group");
        log_info("========================================");

        constexpr int64_t M = 8;
        constexpr int64_t N = 4;
        constexpr int64_t G = 2; // 2 groups
        constexpr size_t nelems = M * N;

        // Group 0: smaller positive values, Group 1: larger range including negative
        std::vector<float> input_f32_ref = {// Group 0 (rows 0-3): range [0, 4]
                0.0f, 1.0f, 2.0f, 3.0f, 0.5f, 1.5f, 2.5f, 3.5f, 1.0f, 2.0f,
                3.0f, 4.0f, 0.0f, 0.5f, 1.0f, 1.5f,
                // Group 1 (rows 4-7): range [-2, 10]
                -2.0f, 0.0f, 2.0f, 4.0f, -1.0f, 2.0f, 5.0f, 7.0f, 0.0f, 3.0f,
                6.0f, 8.0f, 1.0f, 4.0f, 8.0f, 10.0f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        log_info("Source: BF16, Dest: U8 (asymmetric per-group)");
        log_info("Shape: [", M, ", ", N, "], Groups: ", G);

        std::vector<uint8_t> output_u8(nelems, 0);
        std::vector<float> computed_scales(G * N, 0.0f);
        std::vector<int32_t> computed_zps(G * N, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::u8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = computed_scales.data();
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {G, N};

        params.quant_params.zero_point.buff = computed_zps.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {G, N};

        status_t status
                = reorder_direct(input_bf16.data(), output_u8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Group 0 scales: [", computed_scales[0], ", ",
                computed_scales[1], ", ", computed_scales[2], ", ",
                computed_scales[3], "]");
        log_info("Group 1 scales: [", computed_scales[4], ", ",
                computed_scales[5], ", ", computed_scales[6], ", ",
                computed_scales[7], "]");

        // VALIDATION: Dequantize per-group and compare
        int64_t group_size = M / G;
        float max_error = 0.0f;
        for (int64_t g = 0; g < G; ++g) {
            for (int64_t m_local = 0; m_local < group_size; ++m_local) {
                int64_t m = g * group_size + m_local;
                for (int64_t n = 0; n < N; ++n) {
                    size_t idx = m * N + n;
                    size_t param_idx = g * N + n;
                    float scale = computed_scales[param_idx];
                    int32_t zp = computed_zps[param_idx];
                    float dequant
                            = (static_cast<float>(output_u8[idx]) - zp) * scale;
                    float original = bf16_to_float(input_bf16[idx]);
                    float error = std::abs(dequant - original);
                    max_error = std::max(max_error, error);
                }
            }
        }

        float max_scale = *std::max_element(
                computed_scales.begin(), computed_scales.end());
        float tolerance = max_scale / 2.0f + 0.05f;

        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// F32 -> S8 Symmetric Dynamic Quantization (Per-Tensor) - Additional test
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_f32_to_s8_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: F32 -> S8 Symmetric Per-Tensor");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> input_f32 = {-5.0f, -3.0f, -1.0f, 0.0f, 1.0f, 2.0f,
                3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, -8.0f, -6.0f, -4.0f, -2.0f};

        log_info("Source: F32, Dest: S8 (symmetric)");
        log_info("Shape: [", M, ", ", N, "], Range: [-8, 8]");

        std::vector<int8_t> output_s8(nelems, 0);
        float computed_scale = 0.0f;

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = &computed_scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1};

        status_t status
                = reorder_direct(input_f32.data(), output_s8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Computed scale: ", computed_scale, " (zp = 0 implicit)");

        // VALIDATION: Dequantize and compare
        float max_error = 0.0f;
        for (size_t i = 0; i < nelems; ++i) {
            float dequant = static_cast<float>(output_s8[i]) * computed_scale;
            float error = std::abs(dequant - input_f32[i]);
            max_error = std::max(max_error, error);
        }

        float tolerance = computed_scale / 2.0f + 0.01f;
        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// BF16 -> U8 Asymmetric Dynamic Quantization (Per-Tensor)
//------------------------------------------------------------------------------
int run_lowoha_reorder_dynamic_quant_bf16_to_u8_test() {
    try {
        log_info("========================================");
        log_info("Dynamic Quant: BF16 -> U8 Asymmetric Per-Tensor");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Asymmetric data (range [0.5, 10.5])
        std::vector<float> input_f32_ref = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f,
                5.0f, 6.0f, 7.0f, 7.5f, 8.0f, 8.5f, 9.0f, 9.5f, 10.0f, 10.5f};

        std::vector<uint16_t> input_bf16(nelems);
        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        log_info("Source: BF16, Dest: U8 (asymmetric)");
        log_info("Shape: [", M, ", ", N, "], Range: [0.5, 10.5]");

        std::vector<uint8_t> output_u8(nelems, 0);
        float computed_scale = 0.0f;
        int32_t computed_zp = 0;

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::u8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = &computed_scale;
        params.quant_params.scale.dt = data_type_t::f32;
        params.quant_params.scale.dims = {1, 1};

        params.quant_params.zero_point.buff = &computed_zp;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, 1};

        status_t status
                = reorder_direct(input_bf16.data(), output_u8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        log_info("Computed scale: ", computed_scale, ", zp: ", computed_zp);

        // VALIDATION: Dequantize and compare
        float max_error = 0.0f;
        for (size_t i = 0; i < nelems; ++i) {
            float dequant = (static_cast<float>(output_u8[i]) - computed_zp)
                    * computed_scale;
            float original = bf16_to_float(input_bf16[i]);
            float error = std::abs(dequant - original);
            max_error = std::max(max_error, error);
        }

        float tolerance = computed_scale / 2.0f + 0.05f;
        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//==============================================================================
// BF16 Scale Tests
//==============================================================================

//------------------------------------------------------------------------------
// Test: BF16 to S8 Per-Tensor Quantization with BF16 Scale
//------------------------------------------------------------------------------
int run_lowoha_reorder_bf16_scale_per_tensor_quant_test() {
    try {
        log_info("========================================");
        log_info("BF16 Scale: BF16 -> S8 Per-Tensor Quantization");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Scale stored as bf16 (0.5f converted to bf16)
        uint16_t scale_bf16 = float_to_bf16(0.5f);
        float scale_f32_ref
                = bf16_to_float(scale_bf16); // back-convert for verification
        int32_t zero_point = 0;

        std::vector<uint16_t> input_bf16(nelems);
        std::vector<float> input_f32_ref
                = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f,
                        2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f};

        for (size_t i = 0; i < nelems; ++i) {
            input_bf16[i] = float_to_bf16(input_f32_ref[i]);
        }

        log_info("Scale stored as bf16: 0x", std::hex, scale_bf16, std::dec,
                " (≈", scale_f32_ref, ")");

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::bf16;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.quant_params.scale.buff = &scale_bf16;
        params.quant_params.scale.dt = data_type_t::bf16; // <-- bf16 scale
        params.quant_params.scale.dims = {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, 1};

        status_t status
                = reorder_direct(input_bf16.data(), output_int8.data(), params);
        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32_ref[i] / scale_f32_ref)
                    + zero_point);
            expected = std::max(-128, std::min(127, expected));
            if (output_int8[i] != static_cast<int8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_int8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("BF16 scale per-tensor quantization test PASSED!");
        } else {
            log_error("BF16 scale per-tensor quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// Test: S8 to BF16 Per-Channel Dequantization with BF16 Scales
//------------------------------------------------------------------------------
int run_lowoha_reorder_bf16_scale_per_channel_dequant_test() {
    try {
        log_info("========================================");
        log_info("BF16 Scale: S8 -> BF16 Per-Channel Dequantization");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        // Per-channel scales stored as bf16
        std::vector<float> scales_f32 = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<uint16_t> scales_bf16(N);
        std::vector<float> scales_f32_ref(N);
        for (int64_t j = 0; j < N; ++j) {
            scales_bf16[j] = float_to_bf16(scales_f32[j]);
            scales_f32_ref[j] = bf16_to_float(scales_bf16[j]);
        }

        std::vector<int32_t> zero_points = {0, 10, -10, 5};

        std::vector<int8_t> input_int8
                = {-8, -3, 0, 5, 0, 1, -2, 6, 4, 5, 4, 7, 8, 15, 10, 10};

        log_info("Per-channel bf16 scales: [", scales_f32_ref[0], ", ",
                scales_f32_ref[1], ", ", scales_f32_ref[2], ", ",
                scales_f32_ref[3], "]");

        std::vector<uint16_t> output_bf16(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::s8;
        params.dst_dtype = data_type_t::bf16;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.quant_params.scale.buff = scales_bf16.data();
        params.quant_params.scale.dt = data_type_t::bf16; // <-- bf16 scales
        params.quant_params.scale.dims = {1, N};
        params.quant_params.zero_point.buff = zero_points.data();
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, N};

        status_t status
                = reorder_direct(input_int8.data(), output_bf16.data(), params);
        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                size_t idx = i * N + j;
                float expected
                        = (static_cast<float>(input_int8[idx]) - zero_points[j])
                        * scales_f32_ref[j];
                float actual = bf16_to_float(output_bf16[idx]);
                if (std::abs(actual - expected) > 0.1f) {
                    log_error("Mismatch at [", i, ",", j, "]: expected ",
                            expected, ", got ", actual);
                    all_correct = false;
                }
            }
        }

        if (all_correct) {
            log_info("BF16 scale per-channel dequantization test PASSED!");
        } else {
            log_error("BF16 scale per-channel dequantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// Test: FP32 to S8 Per-Tensor Quantization with BF16 Scale
//------------------------------------------------------------------------------
int run_lowoha_reorder_bf16_scale_f32_to_s8_test() {
    try {
        log_info("========================================");
        log_info("BF16 Scale: FP32 -> S8 Per-Tensor Quantization");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        uint16_t scale_bf16 = float_to_bf16(0.75f);
        float scale_f32_ref = bf16_to_float(scale_bf16);
        int32_t zero_point = 5;

        std::vector<float> input_f32 = {-3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f,
                3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, -4.0f, -5.0f, -6.0f, -7.0f};

        log_info(
                "Scale as bf16: ≈", scale_f32_ref, ", zero_point=", zero_point);

        std::vector<int8_t> output_int8(nelems, 0);

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.quant_params.scale.buff = &scale_bf16;
        params.quant_params.scale.dt = data_type_t::bf16; // <-- bf16 scale
        params.quant_params.scale.dims = {1, 1};
        params.quant_params.zero_point.buff = &zero_point;
        params.quant_params.zero_point.dt = data_type_t::s32;
        params.quant_params.zero_point.dims = {1, 1};

        status_t status
                = reorder_direct(input_f32.data(), output_int8.data(), params);
        if (status != status_t::success) {
            log_error("LOWOHA reorder failed!");
            return NOT_OK;
        }

        bool all_correct = true;
        for (size_t i = 0; i < nelems; ++i) {
            int32_t expected = static_cast<int32_t>(
                    std::nearbyint(input_f32[i] / scale_f32_ref) + zero_point);
            expected = std::max(-128, std::min(127, expected));
            if (output_int8[i] != static_cast<int8_t>(expected)) {
                log_error("Mismatch at index ", i, ": expected ", expected,
                        ", got ", static_cast<int>(output_int8[i]));
                all_correct = false;
            }
        }

        if (all_correct) {
            log_info("BF16 scale FP32->S8 quantization test PASSED!");
        } else {
            log_error("BF16 scale FP32->S8 quantization test FAILED!");
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//------------------------------------------------------------------------------
// Test: Dynamic Quantization (F32 → S8) with BF16 Scale Output Buffer
//------------------------------------------------------------------------------
int run_lowoha_reorder_bf16_scale_dynamic_quant_test() {
    try {
        log_info("========================================");
        log_info("BF16 Scale: F32 -> S8 Dynamic Quant (bf16 scale output)");
        log_info("========================================");

        constexpr int64_t M = 4;
        constexpr int64_t N = 4;
        constexpr size_t nelems = M * N;

        std::vector<float> input_f32 = {-5.0f, -3.0f, -1.0f, 0.0f, 1.0f, 2.0f,
                3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, -8.0f, -6.0f, -4.0f, -2.0f};

        log_info("Source: F32, Dest: S8 (symmetric), Scale output: bf16");
        log_info("Shape: [", M, ", ", N, "], Range: [-8, 8]");

        std::vector<int8_t> output_s8(nelems, 0);
        uint16_t computed_scale_bf16 = 0; // bf16 output buffer

        reorder_params_t params;
        params.src_dtype = data_type_t::f32;
        params.dst_dtype = data_type_t::s8;
        params.src_shape = {M, N};
        params.dst_shape = {M, N};
        params.dynamic_quant = true;

        params.quant_params.scale.buff = &computed_scale_bf16;
        params.quant_params.scale.dt = data_type_t::bf16; // <-- bf16 output
        params.quant_params.scale.dims = {1, 1};
        // zp = nullptr → symmetric

        status_t status
                = reorder_direct(input_f32.data(), output_s8.data(), params);
        if (status != status_t::success) {
            log_error("Quantization failed!");
            return NOT_OK;
        }

        float computed_scale_f32 = bf16_to_float(computed_scale_bf16);
        log_info("Computed scale (bf16 → f32): ", computed_scale_f32,
                " (raw bf16: 0x", std::hex, computed_scale_bf16, std::dec, ")");

        // Expected: scale = max(|-8|, |8|) / 127 = 8/127 ≈ 0.063
        float expected_scale = 8.0f / 127.0f;
        float expected_scale_bf16
                = bf16_to_float(float_to_bf16(expected_scale));

        log_info("Expected scale (bf16-rounded): ", expected_scale_bf16);

        // Validate scale was computed and stored correctly as bf16
        if (std::abs(computed_scale_f32 - expected_scale_bf16) < 0.01f) {
            log_info("Scale value correct.");
        } else {
            log_error("Scale mismatch: expected ≈", expected_scale_bf16,
                    ", got ", computed_scale_f32);
            return NOT_OK;
        }

        // Validate quantized values via dequant round-trip
        float max_error = 0.0f;
        for (size_t i = 0; i < nelems; ++i) {
            float dequant
                    = static_cast<float>(output_s8[i]) * computed_scale_f32;
            float error = std::abs(dequant - input_f32[i]);
            max_error = std::max(max_error, error);
        }

        // Tolerance is slightly larger because bf16 scale loses precision
        float tolerance = computed_scale_f32 / 2.0f + 0.05f;
        if (max_error <= tolerance) {
            log_info("PASSED! Max dequant error: ", max_error,
                    " <= tolerance: ", tolerance);
        } else {
            log_error("FAILED! Max dequant error: ", max_error,
                    " > tolerance: ", tolerance);
            return NOT_OK;
        }

    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//==============================================================================
// Weight Prepack Examples
//
// One example per weight dtype. Each function is self-contained — the
// algo / shape are exposed as plain local variables at the top of the
// function so a reader can swap them in-place to try other backends or
// matrix sizes.
//
// Buffer-ownership patterns demonstrated:
//   f32  : out-of-place — separate weight_buf / prepacked_buf vectors.
//   bf16 : IN-PLACE     — single buffer sized for the prepacked output;
//                         row-major weight written to the head, then
//                         reorder_direct called with src == dst so the
//                         buffer is overwritten in place.
//   s8   : out-of-place — separate weight_buf / prepacked_buf vectors.
//==============================================================================

int run_lowoha_weight_prepack_f32_test() {
    using zendnnl::common::matmul_algo_t;
    using zendnnl::common::size_of;
    using zendnnl::lowoha::matmul::kernel_to_string;

    // Tunable knobs. Only supported algo is aocl_dlp_blocked
    // (onednn_blocked is not supported by the prepack
    // API -- see lowoha_prepack.hpp).
    const matmul_algo_t algo = matmul_algo_t::aocl_dlp_blocked;
    const data_type_t wei_dtype = data_type_t::f32;
    constexpr int64_t K = 8;
    constexpr int64_t N = 16;

    try {
        log_info("========================================");
        log_info("LOWOHA Weight Prepack (two-step): algo=",
                kernel_to_string(algo));
        log_info("========================================");

        const uint32_t elem_size = size_of(wei_dtype);
        if (elem_size == 0) {
            log_error("unsupported wei_dtype (size_of returned 0)");
            return NOT_OK;
        }
        std::vector<uint8_t> weight_buf(static_cast<size_t>(K * N) * elem_size);
        for (size_t i = 0; i < weight_buf.size(); ++i) {
            weight_buf[i] = static_cast<uint8_t>(i & 0xff);
        }
        log_info("Input weight: K=", K, ", N=", N, ", elem_size=", elem_size,
                " bytes (row-major)");

        // Fill the prepack-specific fields directly on reorder_params_t.
        // Setting rp.is_prepack = true switches reorder_direct into prepack
        // mode; the other reorder_params_t fields are ignored.
        reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.algo = algo;
        rp.prepack.wei_dtype = wei_dtype;
        rp.prepack.src_dtype = wei_dtype;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        rp.prepack.transposed = false;

        // Step 1: query the required prepacked-buffer size.
        const size_t prepack_size = weight_prepack_size(rp);
        if (prepack_size == 0) {
            log_error("weight_prepack_size failed!");
            return NOT_OK;
        }
        log_info("weight_prepack_size: required=", prepack_size, " bytes");

        // Step 2: allocate the destination buffer (caller-owned, no special
        // alignment required).
        std::vector<uint8_t> prepacked_buf(prepack_size);

        // Step 3: prepack into the caller-owned buffer via reorder_direct.
        log_info("Calling reorder_direct (prepack): algo=",
                kernel_to_string(algo), ", K=", K, ", N=", N,
                ", ldb=", rp.prepack.ldb,
                ", transposed=false, dst_size=", prepack_size);

        status_t status
                = reorder_direct(weight_buf.data(), prepacked_buf.data(), rp);
        if (status != status_t::success) {
            log_error("reorder_direct (prepack) failed!");
            return NOT_OK;
        }

        log_info(
                "Prepack done: dst=", static_cast<void *>(prepacked_buf.data()),
                ", bytes_used=", prepack_size);
        log_info("Weight prepack example PASSED!");
    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

int run_lowoha_weight_prepack_bf16_test() {
    using zendnnl::common::matmul_algo_t;
    using zendnnl::common::size_of;
    using zendnnl::lowoha::matmul::kernel_to_string;

    // Tunable knobs. Only supported algo is aocl_dlp_blocked
    // (onednn_blocked is not supported by the prepack
    // API -- see lowoha_prepack.hpp).
    const matmul_algo_t algo = matmul_algo_t::aocl_dlp_blocked;
    const data_type_t wei_dtype = data_type_t::bf16;
    constexpr int64_t K = 8;
    constexpr int64_t N = 16;

    try {
        log_info("========================================");
        log_info("LOWOHA Weight Prepack (in-place): algo=",
                kernel_to_string(algo));
        log_info("========================================");

        const uint32_t elem_size = size_of(wei_dtype);
        if (elem_size == 0) {
            log_error("unsupported wei_dtype (size_of returned 0)");
            return NOT_OK;
        }

        // Fill the prepack-specific fields directly on reorder_params_t.
        reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.algo = algo;
        rp.prepack.wei_dtype = wei_dtype;
        rp.prepack.src_dtype = wei_dtype;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        rp.prepack.transposed = false;

        // Step 1: query the required prepacked-buffer size.
        const size_t prepack_size = weight_prepack_size(rp);
        if (prepack_size == 0) {
            log_error("weight_prepack_size failed!");
            return NOT_OK;
        }
        log_info("weight_prepack_size: required=", prepack_size, " bytes");

        // Step 2: allocate ONE buffer sized for the prepacked output.
        // Note: prepack_size >= K * N * elem_size after AOCL's 64-byte
        // alignment + blocking padding, so the row-major weight fits at
        // the head of this buffer with bytes [K * N * elem_size,
        // prepack_size) reserved for AOCL's reorder scratch.
        std::vector<uint8_t> buf(prepack_size);

        // Step 3: write the row-major input weight to the head of the
        // same buffer that will receive the prepacked output.
        const size_t row_major_bytes = static_cast<size_t>(K * N) * elem_size;
        for (size_t i = 0; i < row_major_bytes; ++i) {
            buf[i] = static_cast<uint8_t>(i & 0xff);
        }
        log_info("Input weight: K=", K, ", N=", N, ", elem_size=", elem_size,
                " bytes (row-major, occupies first ", row_major_bytes, " of ",
                prepack_size, " bytes)");

        // Step 4: prepack in place -- same pointer for src and dst.
        // reorder_direct overwrites the buffer with the prepacked layout;
        // the original row-major weight is no longer accessible afterwards.
        log_info("Calling reorder_direct (prepack, in-place): algo=",
                kernel_to_string(algo), ", K=", K, ", N=", N,
                ", ldb=", rp.prepack.ldb,
                ", transposed=false, buf_size=", prepack_size,
                ", src==dst=", static_cast<void *>(buf.data()));

        status_t status = reorder_direct(buf.data(), buf.data(), rp);
        if (status != status_t::success) {
            log_error("reorder_direct (prepack, in-place) failed!");
            return NOT_OK;
        }

        log_info("In-place prepack done: buf=", static_cast<void *>(buf.data()),
                ", bytes_used=", prepack_size,
                " (now holds prepacked layout, row-major weight overwritten)");
        log_info("Weight prepack example PASSED!");
    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

int run_lowoha_weight_prepack_s8_test() {
    using zendnnl::common::matmul_algo_t;
    using zendnnl::common::size_of;
    using zendnnl::lowoha::matmul::kernel_to_string;

    // Tunable knobs. Only supported algo is aocl_dlp_blocked
    // (onednn_blocked is not supported by the prepack
    // API -- see lowoha_prepack.hpp).
    //   src_dtype:      s8 / bf16 / f32 -> s8s8 reorder; u8 -> u8s8 reorder.
    //   sym_group_size: > 0 selects the AOCL DLP s8s8 sym-quant variant;
    //                   0   selects the plain s8s8 reorder.
    const matmul_algo_t algo = matmul_algo_t::aocl_dlp_blocked;
    const data_type_t wei_dtype = data_type_t::s8;
    const data_type_t src_dtype = data_type_t::s8;
    const int sym_group_size = 0;
    constexpr int64_t K = 64;
    constexpr int64_t N = 64;

    try {
        log_info("========================================");
        log_info("LOWOHA Weight Prepack (two-step): algo=",
                kernel_to_string(algo));
        log_info("========================================");

        const uint32_t elem_size = size_of(wei_dtype);
        if (elem_size == 0) {
            log_error("unsupported wei_dtype (size_of returned 0)");
            return NOT_OK;
        }
        std::vector<uint8_t> weight_buf(static_cast<size_t>(K * N) * elem_size);
        for (size_t i = 0; i < weight_buf.size(); ++i) {
            weight_buf[i] = static_cast<uint8_t>(i & 0xff);
        }
        log_info("Input weight: K=", K, ", N=", N, ", elem_size=", elem_size,
                " bytes (row-major)");

        // Fill the prepack-specific fields directly on reorder_params_t.
        reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.algo = algo;
        rp.prepack.wei_dtype = wei_dtype;
        rp.prepack.src_dtype = src_dtype;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        rp.prepack.transposed = false;
        rp.prepack.sym_group_size = sym_group_size;

        // Step 1: query the required prepacked-buffer size.
        const size_t prepack_size = weight_prepack_size(rp);
        if (prepack_size == 0) {
            log_error("weight_prepack_size failed!");
            return NOT_OK;
        }
        log_info("weight_prepack_size: required=", prepack_size, " bytes");

        // Step 2: allocate the destination buffer (caller-owned, no special
        // alignment required).
        std::vector<uint8_t> prepacked_buf(prepack_size);

        // Step 3: prepack into the caller-owned buffer via reorder_direct.
        log_info("Calling reorder_direct (prepack): algo=",
                kernel_to_string(algo), ", K=", K, ", N=", N,
                ", ldb=", rp.prepack.ldb,
                ", transposed=false, sym_group_size=", sym_group_size,
                ", dst_size=", prepack_size);

        status_t status
                = reorder_direct(weight_buf.data(), prepacked_buf.data(), rp);
        if (status != status_t::success) {
            log_error("reorder_direct (prepack) failed!");
            return NOT_OK;
        }

        log_info(
                "Prepack done: dst=", static_cast<void *>(prepacked_buf.data()),
                ", bytes_used=", prepack_size);
        log_info("Weight prepack example PASSED!");
    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

//==============================================================================
// Weight Unreorder Examples
//
// Inverse of the prepack examples. Pack a plain KxN weight, recover it
// with weight_unreorder_size + reorder_direct (is_unreorder), and compare.
// Skips when AOCL-DLP is not built. bf16 and s8 keep the process m_hint
// (default 0, hints off) so pack and unpack share gemm_hints.
//==============================================================================

// Shared prepack -> unreorder -> verify round-trip for one weight dtype.
static int run_lowoha_weight_unreorder_demo(data_type_t wei_dtype,
        data_type_t src_dtype, int64_t K, int64_t N, const char *label) {
    using zendnnl::common::size_of;
    using zendnnl::lowoha::matmul::kernel_to_string;
    using zendnnl::ops::matmul_algo_t;

    const matmul_algo_t algo = matmul_algo_t::aocl_dlp_blocked;

    try {
        log_info("========================================");
        log_info("LOWOHA Weight Unreorder (round-trip): ", label,
                ", algo=", kernel_to_string(algo));
        log_info("========================================");

        const uint32_t elem_size = size_of(wei_dtype);
        if (elem_size == 0) {
            log_error("unsupported wei_dtype (size_of returned 0)");
            return NOT_OK;
        }
        const size_t plain_bytes = static_cast<size_t>(K * N) * elem_size;

        std::vector<uint8_t> weight_buf(plain_bytes);
        for (size_t i = 0; i < weight_buf.size(); ++i) {
            weight_buf[i] = static_cast<uint8_t>((i * 7 + 1) & 0xff);
        }
        log_info("Input weight: K=", K, ", N=", N, ", elem_size=", elem_size,
                " bytes (row-major)");

        // is_prepack packs; the same rp is flipped to is_unreorder below.
        reorder_params_t rp;
        rp.is_prepack = true;
        rp.prepack.algo = algo;
        rp.prepack.wei_dtype = wei_dtype;
        rp.prepack.src_dtype = src_dtype;
        rp.prepack.K = K;
        rp.prepack.N = N;
        rp.prepack.ldb = N;
        rp.prepack.transposed = false;

        const size_t prepack_size = weight_prepack_size(rp);
        if (prepack_size == 0) {
#if ZENDNNL_DEPENDS_AOCLDLP
            if (wei_dtype == data_type_t::f16
                    && !zendnnl::common::zendnnl_platform_info()
                                .get_avx512_f16_status()) {
                log_info(
                        "AVX512-FP16 unavailable; skipping unreorder demo "
                        "for ",
                        label);
                return OK;
            }
            log_error("weight_prepack_size failed for ", label, "!");
            return NOT_OK;
#else
            log_info("AOCL-DLP not built; skipping unreorder demo for ", label);
            return OK;
#endif
        }
        std::vector<uint8_t> packed(prepack_size);
        if (reorder_direct(weight_buf.data(), packed.data(), rp)
                != status_t::success) {
            log_error("reorder_direct (prepack) failed for ", label, "!");
            return NOT_OK;
        }

        rp.is_prepack = false;
        rp.is_unreorder = true;
        const size_t unreorder_size = weight_unreorder_size(rp);
        if (unreorder_size == 0) {
#if ZENDNNL_DEPENDS_AOCLDLP
            if (wei_dtype == data_type_t::f16
                    && !zendnnl::common::zendnnl_platform_info()
                                .get_avx512_f16_status()) {
                log_info(
                        "AVX512-FP16 unavailable; skipping unreorder demo "
                        "for ",
                        label);
                return OK;
            }
#endif
            log_error(
                    "weight_unreorder_size failed after a successful "
                    "prepack for ",
                    label, "!");
            return NOT_OK;
        }
        log_info("weight_unreorder_size: required=", unreorder_size,
                " bytes (plain K*N)");

        std::vector<uint8_t> plain_out(unreorder_size);
        const status_t st = reorder_direct(packed.data(), plain_out.data(), rp);
        if (st == status_t::isa_unsupported) {
            log_info("AVX512-FP16 unavailable; skipping unreorder demo for ",
                    label);
            return OK;
        }
        if (st != status_t::success) {
            log_error("reorder_direct (unreorder) failed for ", label, "!");
            return NOT_OK;
        }

        if (unreorder_size != plain_bytes
                || std::memcmp(plain_out.data(), weight_buf.data(), plain_bytes)
                        != 0) {
            log_error("Unreorder round-trip mismatch for ", label, "!");
            return NOT_OK;
        }
        log_info("Unreorder round-trip PASSED for ", label, " (recovered ",
                plain_bytes, " plain bytes)");
    } catch (const exception_t &ex) {
        std::cout << ex.what() << std::endl;
        return NOT_OK;
    }
    return OK;
}

int run_lowoha_weight_unreorder_f32_test() {
    return run_lowoha_weight_unreorder_demo(
            data_type_t::f32, data_type_t::f32, 8, 16, "f32");
}

int run_lowoha_weight_unreorder_bf16_test() {
    // Wide N so a non-zero m_hint can change NR.
    return run_lowoha_weight_unreorder_demo(
            data_type_t::bf16, data_type_t::bf16, 512, 2048, "bf16");
}

int run_lowoha_weight_unreorder_s8_test() {
    // u8 source appends a column-sum tail; unreorder returns the s8 weights.
    // Wide N so a non-zero m_hint can change NR.
    return run_lowoha_weight_unreorder_demo(
            data_type_t::s8, data_type_t::u8, 512, 2048, "s8 (u8 src, colsum)");
}

} // namespace examples
} // namespace zendnnl
