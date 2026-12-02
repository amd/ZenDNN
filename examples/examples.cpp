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

#include <iostream>
#include "batchmatmul_example.hpp"
#include "compare_op_example.hpp"
#include "embedding_bag_example.hpp"
#include "lowoha_conv2d_example.hpp"
#include "lowoha_group_matmul_example.hpp"
#include "lowoha_matmul_example.hpp"
#include "lowoha_normalization_example.hpp"
#include "lowoha_pooling_example.hpp"
#include "lowoha_reorder_example.hpp"
#include "lowoha_softmax_example.hpp"
#include "matmul_example.hpp"
#include "reorder_example.hpp"
#include "sample_example.hpp"
#include "sdpa_example.hpp"
#include "tensor_example.hpp"

#define OK (0)
#define NOT_OK (1)
// This macro is used inside main(), where the aggregate result is declared.
#define RUN_EXAMPLE(example) \
    do { \
        if ((example)() != OK) { \
            std::cerr << "Example failed: " #example << std::endl; \
            result = NOT_OK; \
        } \
    } while (0)

using namespace zendnnl::interface;
using namespace zendnnl::examples;

int main() {
    int result = OK;
    try {
        /** Tensor functionality examples.
     *  Demonstrates strided, unaligned allocation, aligned allocation,
     *  constness of tensor functionalities of tensor.
     */
        RUN_EXAMPLE(tensor_unaligned_allocation_example);
        RUN_EXAMPLE(tensor_aligned_allocation_example);
        RUN_EXAMPLE(tensor_strided_aligned_allocation_example);
        RUN_EXAMPLE(tensor_copy_and_compare_example);
        RUN_EXAMPLE(tensor_move_and_refcount_example);
        RUN_EXAMPLE(tensor_constness_example);
        RUN_EXAMPLE(tensor_create_alike_example);
        RUN_EXAMPLE(tensor_broadcast_example);
        RUN_EXAMPLE(tensor_axes_permutation_example);
        RUN_EXAMPLE(tensor_quantization_example);

        /** MatMul operator functionality examples.
    *  Demonstrates fused post-ops, different data types computation,
    *  strided input MatMul functionalities of MatMul operator.
    */
        RUN_EXAMPLE(matmul_relu_f32_kernel_example);
        RUN_EXAMPLE(matmul_relu_bf16_kernel_example);
        RUN_EXAMPLE(matmul_silu_add_int8_kernel_example);
        RUN_EXAMPLE(matmul_mul_silu_mul_f32_kernel_example);
        RUN_EXAMPLE(matmul_silu_mul_bf16_kernel_example);
        RUN_EXAMPLE(matmul_strided_f32_kernel_example);
        RUN_EXAMPLE(matmul_relu_forced_ref_kernel_example);
        RUN_EXAMPLE(matmul_broadcast_example); //2d mm broadcast example
        RUN_EXAMPLE(run_lowoha_matmul_fp32_test);
        RUN_EXAMPLE(run_lowoha_matmul_f16_test);
        RUN_EXAMPLE(matmul_woq_bf16_kernel_example);
        RUN_EXAMPLE(run_lowoha_matmul_woq_bf16s4_test);
        RUN_EXAMPLE(run_lowoha_matmul_woq_bf16u4_test);
        RUN_EXAMPLE(run_lowoha_matmul_w4a8_test);
        RUN_EXAMPLE(run_lowoha_matmul_w4a8_static_test);
        RUN_EXAMPLE(run_lowoha_matmul_int8_caching_test);

        /** Group matmul (`group_matmul_direct`) operator examples.
     *  Demonstrates group GEMM API for multiple independent matmul operations.
     */
        RUN_EXAMPLE(group_matmul_f32_kernel_example);

        /** Sequential GEMM operator functionality examples.
     *  Demonstrates sequential (linear) GEMM using group_matmul_direct API.
     */
        RUN_EXAMPLE(sequential_gemm_f32_kernel_example);

        /** Group matmul FP32, BF16, and MoE post-op examples.
     *  Demonstrates parallel group GEMM with BF16, and the MoE
     *  weighted-reduce post-op that fuses expert outputs.
     */
        RUN_EXAMPLE(group_matmul_fp32_example);
        RUN_EXAMPLE(group_matmul_bf16_example);
        RUN_EXAMPLE(group_matmul_moe_w4a8_example);
        RUN_EXAMPLE(group_matmul_moe_postop_example);
        RUN_EXAMPLE(group_matmul_gated_act_example);
        RUN_EXAMPLE(group_matmul_fused_moe_example);
        RUN_EXAMPLE(group_matmul_fused_moe_internal_alloc_example);

        /** LOWOHA Conv2D operator functionality examples.
     *  Demonstrates 2D convolution with low-overhead API including:
     *  - Basic FP32 and BF16 convolutions
     *  - Depthwise convolution (MobileNet pattern)
     *  - Strided convolution for downsampling
     *  - Dilated convolution (atrous)
     *  - Reference kernel implementation
     *  - OneDNN vs Reference accuracy comparison
     */
        RUN_EXAMPLE(run_lowoha_conv2d_fp32_test);
        RUN_EXAMPLE(run_lowoha_conv2d_bf16_test);
        RUN_EXAMPLE(run_lowoha_depthwise_conv2d_test);
        RUN_EXAMPLE(run_lowoha_strided_conv2d_test);
        RUN_EXAMPLE(run_lowoha_dilated_conv2d_test);

        /** LOWOHA Reorder operator functionality examples.
     *  Demonstrates data type conversion between BF16 and INT8/UINT8 using
     *  the low-overhead LOWOHA reorder API.
     */
        // BF16 <-> INT8/UINT8 tests
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_int8_test);
        RUN_EXAMPLE(run_lowoha_reorder_int8_to_bf16_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_uint8_test);
        RUN_EXAMPLE(run_lowoha_reorder_uint8_to_bf16_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_per_tensor_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_per_channel_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_per_channel_row_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_per_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_per_group_col_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_mixed_granularity_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_mixed_row_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_batched_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_bf16_per_tensor_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_bf16_per_channel_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_bf16_per_channel_row_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_bf16_per_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_bf16_per_group_col_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_bf16_mixed_granularity_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_bf16_mixed_row_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_strided_2d_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_strided_3d_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_s8_strided_row_padding_test);

        // FP32 <-> INT8/UINT8 tests
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_int8_test);
        RUN_EXAMPLE(run_lowoha_reorder_int8_to_f32_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_uint8_test);
        RUN_EXAMPLE(run_lowoha_reorder_uint8_to_f32_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_per_tensor_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_per_channel_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_per_channel_row_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_per_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_per_group_col_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_mixed_granularity_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_mixed_row_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_batched_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_f32_per_tensor_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_f32_per_channel_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_f32_per_channel_row_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_f32_per_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_f32_per_group_col_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_f32_mixed_granularity_test);
        RUN_EXAMPLE(run_lowoha_reorder_s8_to_f32_mixed_row_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_strided_2d_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_strided_3d_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_s8_strided_row_padding_test);

        // FP32 <-> BF16 tests (with optional scale/zero-point)
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_bf16_simple_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_bf16_with_scale_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_f32_simple_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_f32_with_scale_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_bf16_per_channel_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_bf16_per_group_test);
        RUN_EXAMPLE(run_lowoha_reorder_bf16_to_f32_per_channel_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_bf16_strided_2d_test);
        RUN_EXAMPLE(run_lowoha_reorder_f32_to_bf16_batched_test);

        // Dynamic quantization tests
        RUN_EXAMPLE(run_lowoha_dynamic_per_token_quant_bf16_s8_native_example);

        // ---- BF16 -> S8 Symmetric Tests ----
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_per_tensor_test); // BF16->S8 per-tensor
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_per_channel_row_test); // BF16->S8 per-token

        // ---- F32 -> S8 Symmetric Tests ----
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_per_channel_col_test); // F32->S8 per-column
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_per_group_row_test); // F32->S8 per-group
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_f32_to_s8_test); // F32->S8 per-tensor

        // ---- Compute-Only Mode ----
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_compute_only_test); // Compute scale only

        // ---- F32 -> U8 Asymmetric Tests ----
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_f32_to_u8_test); // F32->U8 per-tensor
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_f32_to_u8_per_col_test); // F32->U8 per-column

        // ---- BF16 -> U8 Asymmetric Tests ----
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_bf16_to_u8_test); // BF16->U8 per-tensor
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_bf16_to_u8_per_token_test); // BF16->U8 per-token
        RUN_EXAMPLE(
                run_lowoha_reorder_dynamic_quant_bf16_to_u8_per_group_test); // BF16->U8 per-group

        // BF16 scale tests (scale buffer stored as bf16 instead of f32)
        RUN_EXAMPLE(
                run_lowoha_reorder_bf16_scale_per_tensor_quant_test); // BF16->S8 with bf16 scale
        RUN_EXAMPLE(
                run_lowoha_reorder_bf16_scale_per_channel_dequant_test); // S8->BF16 with bf16 scales
        RUN_EXAMPLE(
                run_lowoha_reorder_bf16_scale_f32_to_s8_test); // FP32->S8 with bf16 scale
        RUN_EXAMPLE(
                run_lowoha_reorder_bf16_scale_dynamic_quant_test); // Dynamic quant with bf16 scale output

        // Weight prepack examples (lowoha_operators/reorder/prepack).
        // Each example exposes algo + shape as tunable local variables at
        // the top of the function body — flip them to try other backends.
        RUN_EXAMPLE(run_lowoha_weight_prepack_f32_test); // F32 weight prepack
        RUN_EXAMPLE(run_lowoha_weight_prepack_bf16_test); // BF16 weight prepack
        RUN_EXAMPLE(run_lowoha_weight_prepack_s8_test); // S8 weight prepack

        // Weight unreorder. bf16 and s8 keep the process m_hint (default 0, hints off).
        RUN_EXAMPLE(
                run_lowoha_weight_unreorder_f32_test); // F32 weight unreorder
        RUN_EXAMPLE(
                run_lowoha_weight_unreorder_bf16_test); // BF16 weight unreorder
        RUN_EXAMPLE(run_lowoha_weight_unreorder_s8_test); // S8 weight unreorder

        /** LOWOHA Softmax operator functionality examples.
     *  Demonstrates softmax, log-softmax, and softmin operations using the
     *  low-overhead LOWOHA API with support for multi-dimensional tensors.
     */
        RUN_EXAMPLE(run_lowoha_softmax_fp32_test);
        RUN_EXAMPLE(run_lowoha_softmax_bf16_test);
        RUN_EXAMPLE(run_lowoha_softmin_fp32_test);

        /** LOWOHA Normalization operator functionality examples.
     *  Demonstrates LayerNorm, RMSNorm, and BatchNorm operations using the
     *  low-overhead LOWOHA API with FP32 data type.
     */
        RUN_EXAMPLE(run_lowoha_layer_norm_fp32_example);
        RUN_EXAMPLE(run_lowoha_layer_norm_3d_fp32_example);
        RUN_EXAMPLE(run_lowoha_rms_norm_fp32_example);
        RUN_EXAMPLE(run_lowoha_rms_norm_dynamic_quant_example);
        RUN_EXAMPLE(run_lowoha_batch_norm_fp32_example);
        RUN_EXAMPLE(run_lowoha_fused_add_rms_norm_fp32_example);

        /** LOWOHA Pooling operator functionality examples.
     *  Demonstrates max pooling and average pooling operations using the
     *  low-overhead LOWOHA API with various configurations.
     */
        RUN_EXAMPLE(run_lowoha_maxpool_fp32_test);
        RUN_EXAMPLE(run_lowoha_avgpool_fp32_test);
        RUN_EXAMPLE(run_lowoha_maxpool_bf16_test);
        RUN_EXAMPLE(run_lowoha_avgpool_padding_modes_test);

        /** BatchMatMul operator functionality examples.
     *  Demonstrates fused post-ops, different data types computation,
     */
        RUN_EXAMPLE(batch_matmul_relu_f32_kernel_example);
        RUN_EXAMPLE(batch_matmul_wei2d_relu_f32_kernel_example);
        RUN_EXAMPLE(batch_matmul_inp2d_relu_f32_kernel_example);
        RUN_EXAMPLE(batch_matmul_relu_bf16_kernel_example);
        RUN_EXAMPLE(batch_matmul_relu_forced_ref_kernel_example);
        RUN_EXAMPLE(batch_matmul_mul_silu_mul_f32_kernel_example);
        RUN_EXAMPLE(batch_matmul_silu_mul_bf16_kernel_example);
        RUN_EXAMPLE(batchmatmul_broadcast_example);

        /** Reorder operator functionality examples.
     *  Demonstrates reordering memory from contiguous to blocked format and vice versa,
     *  inplace reorder functionalities of Reorder operator.
     */
        RUN_EXAMPLE(reorder_outofplace_f32_kernel_contiguous_blocked_example);
        RUN_EXAMPLE(reorder_outofplace_s8_kernel_contiguous_blocked_example);
        RUN_EXAMPLE(
                reorder_outofplace_matmul_relu_f32_kernel_contiguous_blocked_example);
        RUN_EXAMPLE(reorder_inplace_bf16_kernel_contiguous_blocked_example);
        RUN_EXAMPLE(
                reorder_inplace_matmul_relu_bf16_kernel_contiguous_blocked_example);
        RUN_EXAMPLE(reorder_outofplace_bf16_kernel_blocked_contiguous_example);
        RUN_EXAMPLE(reorder_inplace_s8_kernel_blocked_contiguous_example);
        RUN_EXAMPLE(reorder_unreorder_outofplace_bf16_kernel_example);

        /** Compare operator functionality examples.
     *  Demonstrates compare operator usage for comparison of tensors.
     */
        RUN_EXAMPLE(compare_op_example);
        RUN_EXAMPLE(compare_ref_and_aocl_matmul_kernel_example);

        /** Embedding Bag operator functionality examples.
     *  Demonstrates embedding bag operator usage for efficient lookup of embeddings.
     */
        RUN_EXAMPLE(embedding_bag_f32_kernel_example);
        RUN_EXAMPLE(embedding_bag_f32_forced_ref_kernel_example);
        RUN_EXAMPLE(embedding_f32_kernel_example);
        RUN_EXAMPLE(embedding_bag_f16_kernel_example);
        RUN_EXAMPLE(embedding_bag_u4_kernel_example);
        RUN_EXAMPLE(embedding_bag_u4_ref_kernel_example);
        RUN_EXAMPLE(embedding_bag_s8_f16_kernel_example);
        RUN_EXAMPLE(group_embedding_bag_direct_example);

        /** Sample functionality examples.
     *
     */
        RUN_EXAMPLE(sample_f32_kernel_example);
        RUN_EXAMPLE(sample_bf16_kernel_example);

        /** SDPA encoder functionality examples.
     *  Demonstrates SDPA encoder operator usage for transformer attention.
     */
        RUN_EXAMPLE(sdpa_example);
        RUN_EXAMPLE(sdpa_direct_example);

        return result;
    } catch (const zendnnl::error_handling::exception_t &e) {
        std::cerr << "ZenDNN exception caught in main: " << e.what()
                  << std::endl;
        return NOT_OK;
    } catch (const std::exception &e) {
        std::cerr << "Standard exception caught in main: " << e.what()
                  << std::endl;
        return NOT_OK;
    } catch (...) {
        std::cerr << "Unknown exception caught in main" << std::endl;
        return NOT_OK;
    }
}
