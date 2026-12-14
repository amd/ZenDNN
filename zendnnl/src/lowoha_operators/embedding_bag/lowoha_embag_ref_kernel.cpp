/********************************************************************************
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

#include "lowoha_embag_ref_kernel.hpp"
#include <cmath>

namespace zendnnl {
namespace lowoha {
namespace embag {

template <typename InType, typename IndexType, typename OffsetType,
        typename OutType>
void embag_ref_kernel(
        const InType *input, // [num_embeddings, width] - embedding table
        const float *weights, // [indsz] or nullptr if is_weights == false
        const IndexType *indices, // [indsz] - indices into embedding table
        const OffsetType *offsets, // [offsz] - start positions of each bag
        OutType *dst, // [offsz, width] with stride dst_stride - output buffer
        int64_t width, // embedding dimension
        int64_t indsz, // number of indices
        int64_t offsz, // number of bags
        int64_t padidx, // padding index to skip
        bool is_weights, // whether weights are used
        embag_algo_t algo, // REDUCE_SUM, REDUCE_MEAN, REDUCE_MAX
        int64_t dst_stride, // stride between output rows
        bool include_last_offset, // whether to include the last offset
        bool requested_f16_accum // F16 FMA accumulation for this call
) {

    // Determine if we need type conversions
    constexpr bool input_is_bf16 = std::is_same_v<InType, uint16_t>;
    constexpr bool input_is_f16 = std::is_same_v<InType, float16_t>;
    constexpr bool output_is_bf16 = std::is_same_v<OutType, bfloat16_t>;
    constexpr bool output_is_f16 = std::is_same_v<OutType, float16_t>;

    // Accumulation mode is an argument of this call. group_embedding_bag_direct
    // runs mixed F16/F32 reference kernels from an OpenMP parallel region, so
    // reading embag_config_t::accum_type here would race. The dtype guard keeps
    // non-F16 combinations on the F32 path.
    const bool use_f16_accum
            = requested_f16_accum && (input_is_f16 || output_is_f16);

    // Temporary buffers for type conversion
    std::vector<float> temp_input_row;
    std::vector<float> temp_output_row;
    std::vector<float16_t> f16_accum_row;
    std::vector<float16_t> f16_input_row;

    if constexpr (input_is_bf16 || input_is_f16) {
        temp_input_row.resize(static_cast<size_t>(width));
    }

    if constexpr (output_is_bf16 || output_is_f16) {
        temp_output_row.resize(static_cast<size_t>(width));
    }

    if (use_f16_accum) {
        f16_accum_row.resize(static_cast<size_t>(width));
        if constexpr (!input_is_f16) {
            f16_input_row.resize(static_cast<size_t>(width));
        }
    }

    bool is_embedding = (offsets == nullptr) ? true : false;
    int64_t outer_loop = is_embedding ? indsz : offsz;

    // Iterate over the offsets
    for (int64_t oi = 0; oi < outer_loop; ++oi) {
        int64_t start = is_embedding ? oi : offsets[oi];
        int64_t end = is_embedding
                ? oi + 1
                : (include_last_offset
                                  ? offsets[oi + 1]
                                  : (oi < offsz - 1 ? offsets[oi + 1] : indsz));
        auto dst_offset = oi * dst_stride;
        float wt_sum = 0;
        bool first_valid_index = true;

        if constexpr (input_is_f16 || output_is_f16) {
            if (use_f16_accum) {
                // ── F16 FMA accumulation path ──
                // Mirrors the native _mm512_fmadd_ph kernel: each FMA result is rounded
                // to FP16 before the next accumulation step.
                std::fill(f16_accum_row.begin(), f16_accum_row.end(),
                        float16_t(0.0f));

                for (auto i = start; i < end; ++i) {
                    if (indices[i] != padidx) {
                        auto input_offset = indices[i] * width;
                        float wt_f32 = is_weights ? weights[i] : 1.0f;
                        float16_t wt = float16_t(wt_f32);
                        wt_sum += wt_f32;

                        const float16_t *f16_row;
                        if constexpr (input_is_f16) {
                            f16_row = &input[input_offset];
                        } else if constexpr (input_is_bf16) {
                            const uint16_t *bf16_row
                                    = reinterpret_cast<const uint16_t *>(
                                            &input[input_offset]);
                            bfloat16_t::bf16_to_f32_buf(
                                    bf16_row, temp_input_row.data(), width);
                            float16_t::f32_to_f16(temp_input_row.data(),
                                    f16_input_row.data(), width);
                            f16_row = f16_input_row.data();
                        } else {
                            const float *f32_src
                                    = reinterpret_cast<const float *>(
                                            &input[input_offset]);
                            float16_t::f32_to_f16(
                                    f32_src, f16_input_row.data(), width);
                            f16_row = f16_input_row.data();
                        }

                        if (is_embedding) {
                            for (auto j = 0; j < width; ++j) {
                                f16_accum_row[j] = f16_row[j];
                            }
                        } else {
                            if (algo == embag_algo_t::max) {
                                if (first_valid_index) {
                                    for (auto j = 0; j < width; ++j) {
                                        f16_accum_row[j] = f16_row[j];
                                    }
                                } else {
                                    for (auto j = 0; j < width; ++j) {
                                        float a = static_cast<float>(
                                                f16_accum_row[j]);
                                        float b = static_cast<float>(
                                                f16_row[j]);
                                        f16_accum_row[j]
                                                = float16_t(std::max(a, b));
                                    }
                                }
                            } else {
                                // sum / mean: fmaf with F16 truncation after each step
                                for (auto j = 0; j < width; ++j) {
                                    float in_f32
                                            = static_cast<float>(f16_row[j]);
                                    float wt_f32_cast = static_cast<float>(wt);
                                    float acc_f32 = static_cast<float>(
                                            f16_accum_row[j]);
                                    f16_accum_row[j] = float16_t(std::fmaf(
                                            in_f32, wt_f32_cast, acc_f32));
                                }
                            }
                            first_valid_index = false;
                        }
                    }
                }

                if (!is_embedding && algo == embag_algo_t::mean && wt_sum > 0) {
                    float16_t div = float16_t(wt_sum);
                    for (auto j = 0; j < width; ++j) {
                        float a = static_cast<float>(f16_accum_row[j]);
                        float d = static_cast<float>(div);
                        f16_accum_row[j] = float16_t(a / d);
                    }
                }

                // Store F16 accumulator to output (widen to F32 if needed)
                for (auto j = 0; j < width; ++j) {
                    if constexpr (output_is_f16) {
                        dst[dst_offset + j] = f16_accum_row[j];
                    } else {
                        dst[dst_offset + j] = static_cast<OutType>(
                                static_cast<float>(f16_accum_row[j]));
                    }
                }
            }
        }

        if (!use_f16_accum) {
            // ── Standard F32 accumulation path (original) ──
            float *output_row;
            if constexpr (output_is_bf16 || output_is_f16) {
                output_row = temp_output_row.data();
                std::fill(output_row, output_row + width, 0.0f);
            } else {
                output_row = reinterpret_cast<float *>(&dst[dst_offset]);
                std::fill(output_row, output_row + width, 0.0f);
            }

            // Process all indices in the current bag
            for (auto i = start; i < end; ++i) {
                if (indices[i] != padidx) {
                    auto input_offset = indices[i] * width;
                    auto wt = is_weights ? weights[i] : 1.0f;

                    // Get input row pointer (convert from BF16/F16 if needed)
                    const float *input_row;
                    if constexpr (input_is_f16) {
                        const uint16_t *f16_row
                                = reinterpret_cast<const uint16_t *>(
                                        &input[input_offset]);
                        float16_t::f16_to_f32_buf(
                                f16_row, temp_input_row.data(), width);
                        input_row = temp_input_row.data();
                    } else if constexpr (input_is_bf16) {
                        const uint16_t *bf16_row
                                = reinterpret_cast<const uint16_t *>(
                                        &input[input_offset]);
                        bfloat16_t::bf16_to_f32_buf(
                                bf16_row, temp_input_row.data(), width);
                        input_row = temp_input_row.data();
                    } else {
                        input_row = reinterpret_cast<const float *>(
                                &input[input_offset]);
                    }

                    if (is_embedding) {
                        for (auto j = 0; j < width; ++j) {
                            output_row[j] = input_row[j];
                        }
                    } else {
                        if (first_valid_index) {
                            wt_sum = wt;
                            // Initialize with first valid embedding
                            for (auto j = 0; j < width; ++j) {
                                if (algo != embag_algo_t::max) {
                                    output_row[j] = wt * input_row[j];
                                } else {
                                    output_row[j] = input_row[j];
                                }
                            }
                            first_valid_index = false;
                        } else {
                            // Compute embedding bags as per the algorithm
                            if (algo == embag_algo_t::max) {
                                for (auto j = 0; j < width; ++j) {
                                    if (output_row[j] < input_row[j]) {
                                        output_row[j] = input_row[j];
                                    }
                                }
                            } else {
                                wt_sum += wt;
                                for (auto j = 0; j < width; ++j) {
                                    output_row[j] += wt * input_row[j];
                                }
                            }
                        }
                    }
                }
            }

            if (!is_embedding) {
                // Apply mean normalization if required
                if (algo == embag_algo_t::mean && wt_sum > 0) {
                    for (auto j = 0; j < width; ++j) {
                        output_row[j] /= wt_sum;
                    }
                }
            }

            // Convert output back to BF16/F16 if needed
            if constexpr (output_is_f16) {
                float16_t::f32_to_f16(
                        temp_output_row.data(), &dst[dst_offset], width);
            } else if constexpr (output_is_bf16) {
                bfloat16_t::f32_to_bf16(
                        temp_output_row.data(), &dst[dst_offset], width);
            }
        }
    }
}

// Extracts a signed 4-bit integer from a byte.
// If 'high' is true, extracts the high nibble; otherwise, the low nibble.
// Sign-extends the 4-bit value to an 8-bit signed integer.
inline int8_t extract_int4(int8_t byte, bool high, data_type_t table_dtype) {
    int8_t val = high ? (byte >> 4) & 0x0F : byte & 0x0F;
    if (table_dtype == data_type_t::s4) {
        return (val & 0x08) ? (val | 0xF0) : val;
    } else {
        return val;
    }
}

// Dequantizes a quantized value using scale and zero-point.
inline float dequantize(int8_t val, float scale, float bias) {
    return ((scale * static_cast<int32_t>(val)) + bias);
}

template <bool IsInt4, typename InType, typename IndexType, typename OffsetType,
        typename OutType>
void embag_int8_int4_ref_kernel(const InType *input, const float *weights,
        const IndexType *indices, const OffsetType *offsets, OutType *dst,
        int64_t width, int64_t indsz, int64_t offsz, int64_t padidx,
        bool is_weights, embag_algo_t algo, int64_t dst_stride,
        bool include_last_offset, data_type_t table_dtype, bool fp16_scale_bias,
        bool requested_f16_accum) {

    // Determine if we need type conversions
    constexpr bool output_is_bf16 = std::is_same_v<OutType, bfloat16_t>;
    constexpr bool output_is_f16 = std::is_same_v<OutType, float16_t>;

    // Accumulation mode is an argument of this call. See embag_ref_kernel.
    // Quantized inputs accumulate in F16 only when the output is F16.
    const bool use_f16_accum = requested_f16_accum && output_is_f16;

    std::vector<float> temp_output_row;
    std::vector<float16_t> f16_accum_row;

    if constexpr (output_is_bf16 || output_is_f16) {
        temp_output_row.resize(static_cast<size_t>(width));
    }
    if (use_f16_accum) { f16_accum_row.resize(static_cast<size_t>(width)); }

    bool is_embedding = (offsets == nullptr) ? true : false;
    int64_t outer_loop = is_embedding ? indsz : offsz;
    // 64-bit so idx * row_bytes below does not overflow for an s32 index into
    // a large table.
    const int64_t quantized_size = IsInt4 ? (width + 1) / 2 : width;

    // Iterate over the offsets
    for (int64_t oi = 0; oi < outer_loop; ++oi) {
        int64_t start = is_embedding ? oi : offsets[oi];
        int64_t end = is_embedding
                ? oi + 1
                : (include_last_offset
                                  ? offsets[oi + 1]
                                  : (oi < offsz - 1 ? offsets[oi + 1] : indsz));
        auto dst_offset = oi * dst_stride;
        float wt_sum = 0;
        bool first_valid_index = true;

        if (use_f16_accum) {
            // use_f16_accum being true implies OutType == float16_t (see declaration
            // above); the inner if constexpr is a compile-time guard so that the
            // f16-specific body is not instantiated for non-f16 OutType. No else is
            // needed: for non-f16 OutType this branch is never entered at runtime.
            if constexpr (output_is_f16) {
                // ── F16 FMA accumulation path ──
                // Mirrors the native _mm512_fmadd_ph kernel: each FMA result is
                // rounded to FP16 before the next accumulation step.
                std::fill(f16_accum_row.begin(), f16_accum_row.end(),
                        float16_t(0.0f));

                for (int64_t i = start; i < end; ++i) {
                    const IndexType idx = indices[i];
                    // Compare as int64_t to avoid narrowing padidx to IndexType.
                    if (static_cast<int64_t>(idx) == padidx) { continue; }

                    float wt_f32 = is_weights ? weights[i] : 1.0f;
                    float16_t wt_f16 = float16_t(wt_f32);
                    wt_sum += wt_f32;

                    const auto *row = input
                            + idx
                                    * (quantized_size
                                            + (fp16_scale_bias ? 4 : 8));
                    float16_t scale_f16, bias_f16;
                    if (fp16_scale_bias) {
                        uint16_t s_bits, b_bits;
                        std::memcpy(&s_bits, row + quantized_size,
                                sizeof(uint16_t));
                        std::memcpy(&b_bits, row + quantized_size + 2,
                                sizeof(uint16_t));
                        scale_f16 = float16_t::from_bits(s_bits);
                        bias_f16 = float16_t::from_bits(b_bits);
                    } else {
                        float scale_f32, bias_f32;
                        std::memcpy(&scale_f32, row + quantized_size,
                                sizeof(float));
                        std::memcpy(&bias_f32, row + quantized_size + 4,
                                sizeof(float));
                        scale_f16 = float16_t(scale_f32);
                        bias_f16 = float16_t(bias_f32);
                    }

                    for (int j = 0; j < width; ++j) {
                        int8_t qval;
                        if constexpr (IsInt4) {
                            int8_t packed = row[j / 2];
                            qval = extract_int4(packed, j % 2, table_dtype);
                        } else {
                            qval = row[j];
                        }
                        float16_t qval_f16
                                = float16_t(static_cast<float>(qval));
                        float16_t dequant = float16_t(
                                std::fmaf(static_cast<float>(qval_f16),
                                        static_cast<float>(scale_f16),
                                        static_cast<float>(bias_f16)));

                        if (is_embedding) {
                            f16_accum_row[j]
                                    = float16_t(static_cast<float>(dequant)
                                            * static_cast<float>(wt_f16));
                        } else {
                            if (algo == embag_algo_t::max) {
                                float16_t weighted
                                        = float16_t(static_cast<float>(dequant)
                                                * static_cast<float>(wt_f16));
                                f16_accum_row[j] = first_valid_index
                                        ? weighted
                                        : float16_t(std::max(
                                                  static_cast<float>(
                                                          f16_accum_row[j]),
                                                  static_cast<float>(
                                                          weighted)));
                            } else {
                                f16_accum_row[j] = float16_t(std::fmaf(
                                        static_cast<float>(dequant),
                                        static_cast<float>(wt_f16),
                                        static_cast<float>(f16_accum_row[j])));
                            }
                        }
                    }
                    first_valid_index = false;
                }

                if (!is_embedding && algo == embag_algo_t::mean && wt_sum > 0) {
                    float16_t div = float16_t(wt_sum);
                    for (int j = 0; j < width; ++j) {
                        f16_accum_row[j]
                                = float16_t(static_cast<float>(f16_accum_row[j])
                                        / static_cast<float>(div));
                    }
                }

                for (int j = 0; j < width; ++j) {
                    dst[dst_offset + j] = f16_accum_row[j];
                }
            }
        } else {
            // ── F32 accumulation path (default) ──
            float *output_row;
            if constexpr (output_is_bf16 || output_is_f16) {
                output_row = temp_output_row.data();
                std::fill(output_row, output_row + width, 0.0f);
            } else {
                output_row = reinterpret_cast<float *>(&dst[dst_offset]);
                std::fill(output_row, output_row + width, 0.0f);
            }

            for (int64_t i = start; i < end; ++i) {
                const IndexType idx = indices[i];
                // Compare as int64_t to avoid narrowing padidx to IndexType.
                if (static_cast<int64_t>(idx) == padidx) { continue; }

                float wt = is_weights ? weights[i] : 1.0f;
                wt_sum += wt;

                const auto *row = input
                        + idx * (quantized_size + (fp16_scale_bias ? 4 : 8));
                float scale, bias;
                if (fp16_scale_bias) {
                    uint16_t scale_fp16, bias_fp16;
                    std::memcpy(&scale_fp16, row + quantized_size,
                            sizeof(uint16_t));
                    std::memcpy(&bias_fp16, row + quantized_size + 2,
                            sizeof(uint16_t));
                    scale = half_to_float(scale_fp16);
                    bias = half_to_float(bias_fp16);
                } else {
                    std::memcpy(&scale, row + quantized_size, sizeof(float));
                    std::memcpy(&bias, row + quantized_size + 4, sizeof(float));
                }

                for (int j = 0; j < width; ++j) {
                    int8_t qval;
                    if constexpr (IsInt4) {
                        int8_t packed = row[j / 2];
                        qval = extract_int4(packed, j % 2, table_dtype);
                    } else {
                        qval = row[j];
                    }
                    float val = dequantize(qval, scale, bias) * wt;

                    if (is_embedding) {
                        output_row[j] = val;
                    } else {
                        if (algo == embag_algo_t::max) {
                            if (first_valid_index) {
                                output_row[j] = val;
                            } else {
                                output_row[j] = std::max(output_row[j], val);
                            }
                        } else {
                            output_row[j] += val;
                        }
                    }
                }
                first_valid_index = false;
            }

            if (!is_embedding) {
                if (algo == embag_algo_t::mean && wt_sum > 0) {
                    for (auto j = 0; j < width; ++j) {
                        output_row[j] /= wt_sum;
                    }
                }
            }

            if constexpr (output_is_f16) {
                float16_t::f32_to_f16(
                        temp_output_row.data(), &dst[dst_offset], width);
            } else if constexpr (output_is_bf16) {
                bfloat16_t::f32_to_bf16(
                        temp_output_row.data(), &dst[dst_offset], width);
            }
        }
    }
}

status_t embedding_bag_ref_direct(const void *table, const void *indices,
        const void *offsets, const void *weights, void *dst,
        embag_params_t params) {
    LOG_DEBUG_INFO("Executing embag_ref kernel");
    log_info("Executing embag_ref kernel");

    if (validate_embag_inputs(table, indices, dst, params)
            != status_t::success) {
        return status_t::failure;
    }

    const embag_algo_t algo = params.algo;
    if (algo != embag_algo_t::none && offsets == nullptr) {
        log_error(
                "embedding_bag_ref_direct: offsets required for reduction "
                "operations");
        return status_t::failure;
    }
    if (params.is_weights && weights == nullptr) {
        log_error(
                "embedding_bag_ref_direct: weights required when is_weights is "
                "true");
        return status_t::failure;
    }

    // The reference kernels index the table and the indices array without
    // bounds checks, so reject bad indices and offsets before any write.
    if (validate_embag_index_data(indices, offsets, params)
            != status_t::success) {
        return status_t::failure;
    }

    const void *input = table;
    const float *weights_ = nullptr;

    const int64_t width = params.embedding_dim;
    const int64_t indsz = params.num_indices;
    const int64_t padidx = params.padding_idx;
    int64_t stride = params.dst_stride;
    const bool include_last_offset = params.include_last_offset;
    const bool is_weights = params.is_weights;
    bool is_offsets = (offsets != nullptr) ? true : false;
    int64_t offsz = 0;
    const bool fp16_scale_bias = params.fp16_scale_bias;

    // Get data types
    auto table_dtype = params.dtypes.table;
    auto dst_dtype = params.dtypes.output;
    auto indices_data_type = params.dtypes.indices;
    auto offsets_data_type
            = is_offsets ? params.dtypes.offsets : data_type_t::none;

    // Pass accumulation mode into the reference templates. Do not publish it
    // on embag_config_t::accum_type: group_embedding_bag_direct calls this
    // from an OpenMP parallel region. Same F16-FMA gate as the native
    // AVX512 kernels: F16 table or output, and can_use_f16_fma_kernel(),
    // except unpadded FP32-to-FP16 sums, which the native dispatch runs
    // with FP32 accumulation (f32_to_f16_sum_accumulates_f32).
    [[maybe_unused]] bool is_f16_path = (table_dtype == data_type_t::f16
            || dst_dtype == data_type_t::f16);
#if __GNUC__ >= 12
    bool ref_uses_f16_fma = is_f16_path && can_use_f16_fma_kernel()
            && !f32_to_f16_sum_accumulates_f32(params);
#else
    bool ref_uses_f16_fma = false;
#endif

    if (is_weights) { weights_ = reinterpret_cast<const float *>(weights); }

    // Offsets tensor is optional - when not provided,
    // operates as simple embedding lookup rather than embedding bag aggregation
    if (is_offsets) { offsz = params.num_bags; }

    // Dispatch to appropriate template instantiation based on data types
    if (table_dtype == data_type_t::f32 && dst_dtype == data_type_t::f32) {
        // FP32 input -> FP32 output
        const float *input_f32 = reinterpret_cast<const float *>(input);
        float *dst_f32 = reinterpret_cast<float *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_ref_kernel<float, int64_t, int64_t, float>(input_f32,
                    weights_, indices_, offsets_, dst_f32, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_ref_kernel<float, int32_t, int32_t, float>(input_f32,
                    weights_, indices_, offsets_, dst_f32, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::f32
            && dst_dtype == data_type_t::bf16) {
        // FP32 input -> BF16 output
        const float *input_f32 = reinterpret_cast<const float *>(input);
        bfloat16_t *dst_bf16 = reinterpret_cast<bfloat16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_ref_kernel<float, int64_t, int64_t, bfloat16_t>(input_f32,
                    weights_, indices_, offsets_, dst_bf16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_ref_kernel<float, int32_t, int32_t, bfloat16_t>(input_f32,
                    weights_, indices_, offsets_, dst_bf16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::bf16
            && dst_dtype == data_type_t::f32) {
        // BF16 input -> FP32 output
        const uint16_t *input_bf16 = reinterpret_cast<const uint16_t *>(input);
        float *dst_f32 = reinterpret_cast<float *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_ref_kernel<uint16_t, int64_t, int64_t, float>(input_bf16,
                    weights_, indices_, offsets_, dst_f32, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_ref_kernel<uint16_t, int32_t, int32_t, float>(input_bf16,
                    weights_, indices_, offsets_, dst_f32, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::bf16
            && dst_dtype == data_type_t::bf16) {
        // BF16 input -> BF16 output
        const uint16_t *input_bf16 = reinterpret_cast<const uint16_t *>(input);
        bfloat16_t *dst_bf16 = reinterpret_cast<bfloat16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_ref_kernel<uint16_t, int64_t, int64_t, bfloat16_t>(input_bf16,
                    weights_, indices_, offsets_, dst_bf16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_ref_kernel<uint16_t, int32_t, int32_t, bfloat16_t>(input_bf16,
                    weights_, indices_, offsets_, dst_bf16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::f16
            && dst_dtype == data_type_t::f32) {
        // F16 input -> FP32 output
        const float16_t *input_f16 = reinterpret_cast<const float16_t *>(input);
        float *dst_f32 = reinterpret_cast<float *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_ref_kernel<float16_t, int64_t, int64_t, float>(input_f16,
                    weights_, indices_, offsets_, dst_f32, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_ref_kernel<float16_t, int32_t, int32_t, float>(input_f16,
                    weights_, indices_, offsets_, dst_f32, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::f16
            && dst_dtype == data_type_t::f16) {
        // F16 input -> F16 output
        const float16_t *input_f16 = reinterpret_cast<const float16_t *>(input);
        float16_t *dst_f16 = reinterpret_cast<float16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_ref_kernel<float16_t, int64_t, int64_t, float16_t>(input_f16,
                    weights_, indices_, offsets_, dst_f16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_ref_kernel<float16_t, int32_t, int32_t, float16_t>(input_f16,
                    weights_, indices_, offsets_, dst_f16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::f32
            && dst_dtype == data_type_t::f16) {
        // FP32 input -> F16 output
        const float *input_f32 = reinterpret_cast<const float *>(input);
        float16_t *dst_f16 = reinterpret_cast<float16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_ref_kernel<float, int64_t, int64_t, float16_t>(input_f32,
                    weights_, indices_, offsets_, dst_f16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_ref_kernel<float, int32_t, int32_t, float16_t>(input_f32,
                    weights_, indices_, offsets_, dst_f16, width, indsz, offsz,
                    padidx, is_weights, algo, stride, include_last_offset,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::s8
            && dst_dtype == data_type_t::f32) {
        // INT8 input -> FP32 output
        const int8_t *input_s8 = reinterpret_cast<const int8_t *>(input);
        float *dst_f32 = reinterpret_cast<float *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_int8_int4_ref_kernel<false, int8_t, int64_t, int64_t, float>(
                    input_s8, weights_, indices_, offsets_, dst_f32, width,
                    indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_int8_int4_ref_kernel<false, int8_t, int32_t, int32_t, float>(
                    input_s8, weights_, indices_, offsets_, dst_f32, width,
                    indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::s8
            && dst_dtype == data_type_t::bf16) {
        // INT8 input -> BF16 output
        const int8_t *input_s8 = reinterpret_cast<const int8_t *>(input);
        bfloat16_t *dst_bf16 = reinterpret_cast<bfloat16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_int8_int4_ref_kernel<false, int8_t, int64_t, int64_t,
                    bfloat16_t>(input_s8, weights_, indices_, offsets_,
                    dst_bf16, width, indsz, offsz, padidx, is_weights, algo,
                    stride, include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_int8_int4_ref_kernel<false, int8_t, int32_t, int32_t,
                    bfloat16_t>(input_s8, weights_, indices_, offsets_,
                    dst_bf16, width, indsz, offsz, padidx, is_weights, algo,
                    stride, include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if (table_dtype == data_type_t::s8
            && dst_dtype == data_type_t::f16) {
        // INT8 input -> F16 output
        const int8_t *input_s8 = reinterpret_cast<const int8_t *>(input);
        float16_t *dst_f16 = reinterpret_cast<float16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_int8_int4_ref_kernel<false, int8_t, int64_t, int64_t,
                    float16_t>(input_s8, weights_, indices_, offsets_, dst_f16,
                    width, indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_int8_int4_ref_kernel<false, int8_t, int32_t, int32_t,
                    float16_t>(input_s8, weights_, indices_, offsets_, dst_f16,
                    width, indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if ((table_dtype == data_type_t::s4
                       || table_dtype == data_type_t::u4)
            && dst_dtype == data_type_t::f32) {
        // INT4 input -> FP32 output
        const uint8_t *input_s4 = reinterpret_cast<const uint8_t *>(input);
        float *dst_f32 = reinterpret_cast<float *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_int8_int4_ref_kernel<true, uint8_t, int64_t, int64_t, float>(
                    input_s4, weights_, indices_, offsets_, dst_f32, width,
                    indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_int8_int4_ref_kernel<true, uint8_t, int32_t, int32_t, float>(
                    input_s4, weights_, indices_, offsets_, dst_f32, width,
                    indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if ((table_dtype == data_type_t::s4
                       || table_dtype == data_type_t::u4)
            && dst_dtype == data_type_t::bf16) {
        // INT4 input -> BF16 output
        const uint8_t *input_s4 = reinterpret_cast<const uint8_t *>(input);
        bfloat16_t *dst_bf16 = reinterpret_cast<bfloat16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_int8_int4_ref_kernel<true, uint8_t, int64_t, int64_t,
                    bfloat16_t>(input_s4, weights_, indices_, offsets_,
                    dst_bf16, width, indsz, offsz, padidx, is_weights, algo,
                    stride, include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_int8_int4_ref_kernel<true, uint8_t, int32_t, int32_t,
                    bfloat16_t>(input_s4, weights_, indices_, offsets_,
                    dst_bf16, width, indsz, offsz, padidx, is_weights, algo,
                    stride, include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else if ((table_dtype == data_type_t::s4
                       || table_dtype == data_type_t::u4)
            && dst_dtype == data_type_t::f16) {
        // INT4 input -> F16 output
        const uint8_t *input_s4 = reinterpret_cast<const uint8_t *>(input);
        float16_t *dst_f16 = reinterpret_cast<float16_t *>(dst);
        if (indices_data_type == data_type_t::s64) {
            int64_t *indices_ = (int64_t *)indices;
            int64_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s64) {
                offsets_ = (int64_t *)offsets;
            }
            embag_int8_int4_ref_kernel<true, uint8_t, int64_t, int64_t,
                    float16_t>(input_s4, weights_, indices_, offsets_, dst_f16,
                    width, indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else if (indices_data_type == data_type_t::s32) {
            int32_t *indices_ = (int32_t *)indices;
            int32_t *offsets_ = nullptr;
            if (is_offsets && offsets_data_type == data_type_t::s32) {
                offsets_ = (int32_t *)offsets;
            }
            embag_int8_int4_ref_kernel<true, uint8_t, int32_t, int32_t,
                    float16_t>(input_s4, weights_, indices_, offsets_, dst_f16,
                    width, indsz, offsz, padidx, is_weights, algo, stride,
                    include_last_offset, table_dtype, fp16_scale_bias,
                    ref_uses_f16_fma);
        } else {
            apilog_error("Unsupported data type for indices and offsets");
            return status_t::unimplemented;
        }
    } else {
        LOG_DEBUG_INFO("Unsupported data type combination");
        return status_t::unimplemented;
    }
    return status_t::success;
}

status_t embedding_ref_direct(const void *table, const void *indices,
        const void *weights, void *dst, embag_params_t params) {

    params.algo = embag_algo_t::none;
    return embedding_bag_ref_direct(
            table, indices, nullptr, weights, dst, params);
}

} // namespace embag
} // namespace lowoha
} // namespace zendnnl
