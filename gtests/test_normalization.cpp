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

#include <cmath>
#include <cstring>
#include "common/bfloat16.hpp"
#include "gtest_utils.hpp"
#include <gtest/gtest.h>

/** @brief TestNormalization is a parameterized test class for all normalization types */
class TestNormalization : public ::testing::TestWithParam<NormalizationType> {
protected:
    virtual void SetUp() {
        NormalizationType params = GetParam();
        norm_type = params.norm_type;
        batch = params.batch;
        norm_size = params.norm_size;
        num_channels = params.num_channels;
        shape = params.shape;
        epsilon = params.epsilon;
        use_scale = params.use_scale;
        use_shift = params.use_shift;
        gamma_dt = params.gamma_dt;
        beta_dt = params.beta_dt;
        num_threads = params.num_threads;
        omp_set_num_threads(num_threads);

        total_elements = 1;
        for (auto d : shape) {
            total_elements *= d;
        }

        gamma_size = (norm_type == norm_type_t::BATCH_NORM) ? num_channels
                                                            : norm_size;

        log_info("norm_type: ", norm_type_to_str(norm_type), " batch: ", batch,
                " norm_size: ", norm_size, " total_elements: ", total_elements,
                " epsilon: ", epsilon, " use_scale: ", use_scale,
                " use_shift: ", use_shift, " gamma_dt: ", dtype_info(gamma_dt),
                " beta_dt: ", dtype_info(beta_dt),
                " num_threads: ", num_threads);
    }

    virtual void TearDown() {}

    /**
   * @brief Build a norm_params struct from test fixture members
   */
    norm_params build_params(data_type_t src_dt, data_type_t dst_dt) {
        norm_params np;
        np.norm_type = norm_type;
        np.batch = batch;
        np.norm_size = norm_size;
        np.num_channels = num_channels;
        np.epsilon = epsilon;
        np.use_scale = use_scale;
        np.use_shift = use_shift;
        np.src_dt = src_dt;
        np.dst_dt = dst_dt;
        np.gamma_dt = gamma_dt;
        np.beta_dt = beta_dt;
        np.num_threads = num_threads;
        return np;
    }

    /**
   * @brief Create optional tensors that depend on the normalization type
   */
    void create_optional_tensors(data_type_t src_dt, data_type_t dst_dt) {
        gamma_tensor = use_scale ? tensor_factory.uniform_dist_tensor(
                                           {gamma_size}, gamma_dt, 1.0f)
                                 : tensor_t();

        bool beta_is_shift = norm_type == norm_type_t::LAYER_NORM
                || norm_type == norm_type_t::BATCH_NORM
                || norm_type == norm_type_t::FUSED_LAYER_NORM_ADD;
        // RMS_NORM_ADD_RMS_NORM reads `beta` as its second scale.
        bool needs_beta = (use_shift && beta_is_shift)
                || (use_scale
                        && norm_type == norm_type_t::RMS_NORM_ADD_RMS_NORM);
        beta_tensor = needs_beta ? tensor_factory.uniform_dist_tensor(
                                           {gamma_size}, beta_dt, 1.0f)
                                 : tensor_t();

        if (norm_type == norm_type_t::BATCH_NORM) {
            running_mean_tensor = tensor_factory.uniform_dist_tensor(
                    {num_channels}, data_type_t::f32, 2.0f);
            running_var_tensor = tensor_factory.uniform_dist_tensor(
                    {num_channels}, data_type_t::f32, 1.0f);
            // Ensure running_var is positive
            float *var_ptr = static_cast<float *>(
                    running_var_tensor.get_raw_handle_unsafe());
            for (uint64_t i = 0; i < num_channels; ++i) {
                var_ptr[i] = std::fabs(var_ptr[i]) + 0.1f;
            }
        } else {
            running_mean_tensor = tensor_t();
            running_var_tensor = tensor_t();
        }

        if (norm_type == norm_type_t::FUSED_ADD_RMS_NORM) {
            residual_tensor
                    = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
            residual_tensor_ref = tensor_factory.zero_tensor(shape, src_dt);
            size_t elem_bytes = size_of(src_dt);
            std::memcpy(residual_tensor_ref.get_raw_handle_unsafe(),
                    residual_tensor.get_raw_handle_unsafe(),
                    total_elements * elem_bytes);
        } else if (norm_type == norm_type_t::FUSED_LAYER_NORM_ADD
                || norm_type == norm_type_t::RMS_NORM_ADD_RMS_NORM) {
            // Residual is in the output domain (dst_dt). FUSED_LAYER_NORM_ADD
            // only reads it; RMS_NORM_ADD_RMS_NORM updates each copy in place.
            residual_tensor
                    = tensor_factory.uniform_dist_tensor(shape, dst_dt, 2.0f);
            residual_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);
            size_t elem_bytes = size_of(dst_dt);
            std::memcpy(residual_tensor_ref.get_raw_handle_unsafe(),
                    residual_tensor.get_raw_handle_unsafe(),
                    total_elements * elem_bytes);
        } else {
            residual_tensor = tensor_t();
            residual_tensor_ref = tensor_t();
        }
    }

    /**
   * @brief For FUSED_LAYER_NORM_ADD the residual is a read-only addend; the
   *        native kernel must leave it byte-for-byte identical to the pristine
   *        copy the reference path consumed (residual_tensor_ref, which the
   *        read-only reference kernel never touches). Catches a kernel that
   *        accidentally writes to the residual buffer even when its output is
   *        correct. No-op (returns true) for every other norm type, whose
   *        residual is either absent or legitimately updated in place.
   */
    bool residual_unmodified(data_type_t dst_dt) {
        if (norm_type != norm_type_t::FUSED_LAYER_NORM_ADD) { return true; }
        const void *native_res = residual_tensor.get_raw_handle_unsafe();
        const void *golden_res = residual_tensor_ref.get_raw_handle_unsafe();
        if (native_res == nullptr || golden_res == nullptr) { return false; }
        const size_t nbytes
                = static_cast<size_t>(total_elements) * size_of(dst_dt);
        return std::memcmp(native_res, golden_res, nbytes) == 0;
    }

    /**
   * @brief FUSED_ADD_RMS_NORM and RMS_NORM_ADD_RMS_NORM update the residual in
   *        place, so the native and reference runs must leave matching values
   *        in their copies. No-op for every other norm type
   *        (FUSED_LAYER_NORM_ADD's read-only residual is checked by
   *        residual_unmodified instead).
   */
    void compare_updated_residual(float tol, bool &is_test_successful) {
        if (norm_type != norm_type_t::FUSED_ADD_RMS_NORM
                && norm_type != norm_type_t::RMS_NORM_ADD_RMS_NORM) {
            return;
        }
        compare_norm_tensors(residual_tensor, residual_tensor_ref, shape,
                total_elements, tol, is_test_successful);
    }

    norm_type_t norm_type;
    uint64_t batch;
    uint64_t norm_size;
    uint64_t num_channels;
    std::vector<uint64_t> shape;
    float epsilon;
    bool use_scale, use_shift;
    data_type_t gamma_dt, beta_dt;
    uint32_t num_threads;

    uint64_t total_elements;
    uint64_t gamma_size;

    tensor_t gamma_tensor, beta_tensor;
    tensor_t running_mean_tensor, running_var_tensor;
    tensor_t residual_tensor, residual_tensor_ref;

    tensor_factory_t tensor_factory {};
};

/** @fn TEST_P
 *  @param TestNormalization parameterized test class
 *  @param F32_F32 src=f32, dst=f32
 *  @brief Validates normalization native kernel against reference kernel (f32 I/O)
 */
TEST_P(TestNormalization, F32_F32) {
    data_type_t src_dt = data_type_t::f32;
    data_type_t dst_dt = data_type_t::f32;

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dst_dt);
    auto output_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);

    create_optional_tensors(src_dt, dst_dt);

    norm_params np = build_params(src_dt, dst_dt);

    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np);

    status_t ref_status = normalization_kernel_test(input_tensor,
            output_tensor_ref, gamma_tensor, beta_tensor, running_mean_tensor,
            running_var_tensor, residual_tensor_ref, np,
            norm_algo_t::reference);

    bool is_test_successful
            = (status == status_t::success && ref_status == status_t::success);

    if (is_test_successful) {
        compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                total_elements, NORM_F32_TOL, is_test_successful);
        compare_updated_residual(NORM_F32_TOL, is_test_successful);
        EXPECT_TRUE(residual_unmodified(dst_dt))
                << "FUSED_LAYER_NORM_ADD must not modify the read-only "
                   "residual buffer";
    }

    EXPECT_TRUE(is_test_successful);
}

/** @fn TEST_P
 *  @param TestNormalization parameterized test class
 *  @param BF16_BF16 src=bf16, dst=bf16
 *  @brief Validates normalization native kernel against reference kernel (bf16 I/O)
 */
TEST_P(TestNormalization, BF16_BF16) {
    data_type_t src_dt = data_type_t::bf16;
    data_type_t dst_dt = data_type_t::bf16;

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dst_dt);
    auto output_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);

    create_optional_tensors(src_dt, dst_dt);

    norm_params np = build_params(src_dt, dst_dt);

    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np);

    status_t ref_status = normalization_kernel_test(input_tensor,
            output_tensor_ref, gamma_tensor, beta_tensor, running_mean_tensor,
            running_var_tensor, residual_tensor_ref, np,
            norm_algo_t::reference);

    bool is_test_successful
            = (status == status_t::success && ref_status == status_t::success);

    if (is_test_successful) {
        compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                total_elements, NORM_BF16_TOL, is_test_successful);
        compare_updated_residual(NORM_BF16_TOL, is_test_successful);
        EXPECT_TRUE(residual_unmodified(dst_dt))
                << "FUSED_LAYER_NORM_ADD must not modify the read-only "
                   "residual buffer";
    }

    EXPECT_TRUE(is_test_successful);
}

/** @fn TEST_P
 *  @param TestNormalization parameterized test class
 *  @param BF16_F32 src=bf16, dst=f32
 *  @brief Validates normalization native kernel against reference kernel (bf16 input, f32 output)
 */
TEST_P(TestNormalization, BF16_F32) {
    data_type_t src_dt = data_type_t::bf16;
    data_type_t dst_dt = data_type_t::f32;

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dst_dt);
    auto output_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);

    create_optional_tensors(src_dt, dst_dt);

    norm_params np = build_params(src_dt, dst_dt);

    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np);

    status_t ref_status = normalization_kernel_test(input_tensor,
            output_tensor_ref, gamma_tensor, beta_tensor, running_mean_tensor,
            running_var_tensor, residual_tensor_ref, np,
            norm_algo_t::reference);

    bool is_test_successful
            = (status == status_t::success && ref_status == status_t::success);

    if (is_test_successful) {
        compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                total_elements, NORM_F32_TOL, is_test_successful);
        compare_updated_residual(NORM_F32_TOL, is_test_successful);
        EXPECT_TRUE(residual_unmodified(dst_dt))
                << "FUSED_LAYER_NORM_ADD must not modify the read-only "
                   "residual buffer";
    }

    EXPECT_TRUE(is_test_successful);
}

/** @fn TEST_P
 *  @param TestNormalization parameterized test class
 *  @param F32_BF16 src=f32, dst=bf16
 *  @brief Validates normalization native kernel against reference kernel (f32 input, bf16 output)
 */
TEST_P(TestNormalization, F32_BF16) {
    data_type_t src_dt = data_type_t::f32;
    data_type_t dst_dt = data_type_t::bf16;

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dst_dt);
    auto output_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);

    create_optional_tensors(src_dt, dst_dt);

    norm_params np = build_params(src_dt, dst_dt);

    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np);

    status_t ref_status = normalization_kernel_test(input_tensor,
            output_tensor_ref, gamma_tensor, beta_tensor, running_mean_tensor,
            running_var_tensor, residual_tensor_ref, np,
            norm_algo_t::reference);

    bool is_test_successful
            = (status == status_t::success && ref_status == status_t::success);

    if (is_test_successful) {
        compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                total_elements, NORM_BF16_TOL, is_test_successful);
        compare_updated_residual(NORM_BF16_TOL, is_test_successful);
        EXPECT_TRUE(residual_unmodified(dst_dt))
                << "FUSED_LAYER_NORM_ADD must not modify the read-only "
                   "residual buffer";
    }

    EXPECT_TRUE(is_test_successful);
}

/** @fn TEST_P
 *  @param TestNormalization parameterized test class
 *  @param F16_F16 src=f16, dst=f16
 *  @brief Validates normalization native kernel against reference kernel (f16 I/O).
 *         Skipped at runtime if the platform lacks AVX512-FP16 ISA support.
 */
TEST_P(TestNormalization, F16_F16) {
    data_type_t src_dt = data_type_t::f16;
    data_type_t dst_dt = data_type_t::f16;

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dst_dt);
    auto output_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);

    create_optional_tensors(src_dt, dst_dt);

    norm_params np = build_params(src_dt, dst_dt);

    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np);
    if (status == status_t::isa_unsupported) {
        GTEST_SKIP() << "F16 not supported: requires F16-capable ISA";
    }

    status_t ref_status = normalization_kernel_test(input_tensor,
            output_tensor_ref, gamma_tensor, beta_tensor, running_mean_tensor,
            running_var_tensor, residual_tensor_ref, np,
            norm_algo_t::reference);

    bool is_test_successful
            = (status == status_t::success && ref_status == status_t::success);

    if (is_test_successful) {
        compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                total_elements, NORM_F16_TOL, is_test_successful);
        compare_updated_residual(NORM_F16_TOL, is_test_successful);
        EXPECT_TRUE(residual_unmodified(dst_dt))
                << "FUSED_LAYER_NORM_ADD must not modify the read-only "
                   "residual buffer";
    }

    EXPECT_TRUE(is_test_successful);
}

/** @fn TEST_P
 *  @param TestNormalization parameterized test class
 *  @param F16_F32 src=f16, dst=f32
 *  @brief Validates normalization native kernel against reference kernel
 *         (f16 input, f32 output). Skipped at runtime if F16 ISA is unavailable.
 */
TEST_P(TestNormalization, F16_F32) {
    data_type_t src_dt = data_type_t::f16;
    data_type_t dst_dt = data_type_t::f32;

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dst_dt);
    auto output_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);

    create_optional_tensors(src_dt, dst_dt);

    norm_params np = build_params(src_dt, dst_dt);

    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np);
    if (status == status_t::isa_unsupported) {
        GTEST_SKIP() << "F16 not supported: requires F16-capable ISA";
    }

    status_t ref_status = normalization_kernel_test(input_tensor,
            output_tensor_ref, gamma_tensor, beta_tensor, running_mean_tensor,
            running_var_tensor, residual_tensor_ref, np,
            norm_algo_t::reference);

    bool is_test_successful
            = (status == status_t::success && ref_status == status_t::success);

    if (is_test_successful) {
        compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                total_elements, NORM_F16_TOL, is_test_successful);
        compare_updated_residual(NORM_F16_TOL, is_test_successful);
        EXPECT_TRUE(residual_unmodified(dst_dt))
                << "FUSED_LAYER_NORM_ADD must not modify the read-only "
                   "residual buffer";
    }

    EXPECT_TRUE(is_test_successful);
}

/** @fn TEST_P
 *  @param TestNormalization parameterized test class
 *  @param F32_F16 src=f32, dst=f16
 *  @brief Validates normalization native kernel against reference kernel
 *         (f32 input, f16 output). Skipped at runtime if F16 ISA is unavailable.
 */
TEST_P(TestNormalization, F32_F16) {
    data_type_t src_dt = data_type_t::f32;
    data_type_t dst_dt = data_type_t::f16;

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, src_dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dst_dt);
    auto output_tensor_ref = tensor_factory.zero_tensor(shape, dst_dt);

    create_optional_tensors(src_dt, dst_dt);

    norm_params np = build_params(src_dt, dst_dt);

    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np);
    if (status == status_t::isa_unsupported) {
        GTEST_SKIP() << "F16 not supported: requires F16-capable ISA";
    }

    status_t ref_status = normalization_kernel_test(input_tensor,
            output_tensor_ref, gamma_tensor, beta_tensor, running_mean_tensor,
            running_var_tensor, residual_tensor_ref, np,
            norm_algo_t::reference);

    bool is_test_successful
            = (status == status_t::success && ref_status == status_t::success);

    if (is_test_successful) {
        compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                total_elements, NORM_F16_TOL, is_test_successful);
        compare_updated_residual(NORM_F16_TOL, is_test_successful);
        EXPECT_TRUE(residual_unmodified(dst_dt))
                << "FUSED_LAYER_NORM_ADD must not modify the read-only "
                   "residual buffer";
    }

    EXPECT_TRUE(is_test_successful);
}

/** @fn INSTANTIATE_TEST_SUITE_P
 *  @brief Triggers Normalization parameterized test suite
 */
INSTANTIATE_TEST_SUITE_P(Normalization, TestNormalization,
        ::testing::ValuesIn(normalization_test));

/** @brief Deterministic norm_size values that are NOT multiples of 32.
 *
 *  These force the masked AVX512-FP16 tail path in the F16 normalization
 *  kernels (f16x32_load_tail_typed / f16x32_store_tail_typed, which route
 *  through the f16_maskz_loadu_vec / f16_mask_storeu_vec shims). The set
 *  covers tail-only (1, 31), single-block + tail (33, 47, 63), and
 *  multi-block + tail (95, 129) cases so every loop remainder branch is
 *  exercised. The random `normalization_test` instantiation above only hits
 *  these sizes by chance; this instantiation makes the coverage guaranteed.
 */
static std::vector<NormalizationType> make_norm_tail_cases() {
    const std::vector<uint64_t> tail_sizes = {1, 31, 33, 47, 63, 95, 129};
    // FusedAddRMSNorm is intentionally NOT in this shared suite: the native FP16
    // fused-add kernel needs a strict src_dt == dst_dt == gamma_dt == f16 gate,
    // but this suite pins gamma_dt=f32 (so the F32_F32 / BF16_* fixture variants,
    // which don't skip on missing F16 ISA, stay valid on non-F16 hosts). The
    // dedicated NormalizationFusedTailF16 test below covers the fused-add masked
    // tail with all-f16 dtypes when built with -DZENDNNL_FUSED_ADD_RMS_F16=ON.
    const std::vector<norm_type_t> norm_types = {norm_type_t::RMS_NORM,
            norm_type_t::LAYER_NORM, norm_type_t::FUSED_LAYER_NORM_ADD,
            norm_type_t::RMS_NORM_ADD_RMS_NORM};

    std::vector<NormalizationType> cases;
    cases.reserve(norm_types.size() * tail_sizes.size());
    for (norm_type_t nt : norm_types) {
        for (uint64_t ns : tail_sizes) {
            // Default-construct then fully override every field, so the result is
            // deterministic regardless of the constructor's internal randomization.
            NormalizationType c;
            c.norm_type = nt;
            c.batch = 4; // multiple rows over the tail dimension
            c.norm_size = ns;
            c.num_channels = 0; // unused for non-batch-norm
            c.shape = {c.batch, ns};
            c.epsilon = (nt == norm_type_t::RMS_NORM
                                || nt == norm_type_t::RMS_NORM_ADD_RMS_NORM)
                    ? 1e-6f
                    : 1e-5f;
            c.use_scale = true;
            c.use_shift = (nt == norm_type_t::LAYER_NORM
                    || nt == norm_type_t::FUSED_LAYER_NORM_ADD);
            // Keep gamma/beta f32: the F32_F32/BF16 fixture variants don't skip on
            // missing F16 ISA, so f16 gamma/beta there would fail on non-F16 hosts.
            // The masked shim is still exercised via the f16 src/dst variants.
            c.gamma_dt = data_type_t::f32;
            c.beta_dt = data_type_t::f32;
            c.num_threads = 2;
            cases.push_back(c);
        }
    }
    return cases;
}

/** @fn INSTANTIATE_TEST_SUITE_P
 *  @brief Guaranteed masked-tail coverage for the F16 normalization kernels.
 *         Reuses the same fixture (and its F16 isa_unsupported GTEST_SKIP),
 *         so on non-F16 hosts the F16_* variants skip and the F32/BF16
 *         variants still validate the tail handling for those dtypes.
 */
INSTANTIATE_TEST_SUITE_P(NormalizationTail, TestNormalization,
        ::testing::ValuesIn(make_norm_tail_cases()));

/** @brief Checks the per-row scales of a fused normalization + dynamic
 *         quantization call against the scales of the sequential pipeline
 *         (FP32 normalization output, then per-token dynamic quantization).
 *
 *  The two compute the same FP32 values up to the order of the
 *  multiplications, so F32 scales agree to a few ULPs. A BF16 scale is the
 *  rounding of such a value, so the two are equal or adjacent BF16 values.
 */
static void expect_dynamic_quant_scales_close(const tensor_t &actual,
        const tensor_t &expected, uint64_t batch, data_type_t scale_dt) {
    for (uint64_t b = 0; b < batch; ++b) {
        float a = 0.0f, e = 0.0f, tolerance = 0.0f;
        if (scale_dt == data_type_t::f32) {
            a = static_cast<const float *>(actual.get_raw_handle_unsafe())[b];
            e = static_cast<const float *>(expected.get_raw_handle_unsafe())[b];
            tolerance = std::abs(e) * 1e-6f;
        } else {
            using zendnnl::common::bfloat16_t;
            a = bfloat16_t::bf16_to_f32_val(static_cast<const int16_t *>(
                    actual.get_raw_handle_unsafe())[b]);
            e = bfloat16_t::bf16_to_f32_val(static_cast<const int16_t *>(
                    expected.get_raw_handle_unsafe())[b]);
            tolerance = std::abs(e) * std::ldexp(1.0f, -7);
        }
        EXPECT_NEAR(a, e, tolerance) << "row " << b;
    }
}

/** @brief RMSNorm / FusedAddRMSNorm with direct S8 output against the
 *         sequential pipeline (FP32 normalization output, then per-token
 *         dynamic quantization), for one algorithm.
 */
static void check_rms_norm_dynamic_quant(norm_algo_t algo) {
    const std::vector<uint64_t> norm_sizes = {1, 15, 16, 17, 63, 64, 65, 4096};
    const std::vector<norm_type_t> norm_types
            = {norm_type_t::RMS_NORM, norm_type_t::FUSED_ADD_RMS_NORM};
    const std::vector<data_type_t> scale_dtypes
            = {data_type_t::f32, data_type_t::bf16};
    constexpr uint64_t batch = 4;
    tensor_factory_t factory {};

    for (norm_type_t norm_type : norm_types) {
        for (data_type_t scale_dt : scale_dtypes) {
            for (uint64_t norm_size : norm_sizes) {
                SCOPED_TRACE(::testing::Message()
                        << "algo=" << algo_to_string(algo)
                        << ", norm_type=" << norm_type_to_str(norm_type)
                        << ", norm_size=" << norm_size
                        << ", scale_dt=" << dtype_info(scale_dt));
                const std::vector<uint64_t> shape = {batch, norm_size};
                const size_t nelems = static_cast<size_t>(batch * norm_size);

                auto input = factory.uniform_dist_tensor(
                        shape, data_type_t::bf16, 2.0f);
                auto gamma = factory.uniform_dist_tensor(
                        {norm_size}, data_type_t::f32, 1.0f);
                // The sequential pipeline keeps the normalized value in FP32,
                // as the fused call does: the fused call does not round it to
                // BF16 before quantizing.
                auto norm_output = factory.zero_tensor(shape, data_type_t::f32);
                auto quant_output = factory.zero_tensor(shape, data_type_t::s8);
                tensor_t beta, running_mean, running_var;

                tensor_t residual_sequential, residual_fused;
                if (norm_type == norm_type_t::FUSED_ADD_RMS_NORM) {
                    residual_sequential = factory.uniform_dist_tensor(
                            shape, data_type_t::bf16, 2.0f);
                    residual_fused
                            = factory.zero_tensor(shape, data_type_t::bf16);
                    std::memcpy(residual_fused.get_raw_handle_unsafe(),
                            residual_sequential.get_raw_handle_unsafe(),
                            nelems * size_of(data_type_t::bf16));
                }

                norm_params sequential_params;
                sequential_params.norm_type = norm_type;
                sequential_params.batch = batch;
                sequential_params.norm_size = norm_size;
                sequential_params.epsilon = 1e-6f;
                sequential_params.use_scale = true;
                sequential_params.use_shift = false;
                sequential_params.src_dt = data_type_t::bf16;
                sequential_params.dst_dt = data_type_t::f32;
                sequential_params.gamma_dt = data_type_t::f32;
                sequential_params.num_threads = 2;

                ASSERT_EQ(normalization_kernel_test(input, norm_output, gamma,
                                  beta, running_mean, running_var,
                                  residual_sequential, sequential_params, algo),
                        status_t::success);

                tensor_t expected_output, expected_scale, expected_zp;
                ASSERT_EQ(
                        quant_params_compute(factory, norm_output,
                                data_type_t::f32, data_type_t::s8,
                                {static_cast<int64_t>(batch), 1}, scale_dt,
                                expected_scale, expected_zp, &expected_output),
                        status_t::success);

                auto actual_scale = factory.zero_tensor({batch, 1}, scale_dt);
                norm_params fused_params = sequential_params;
                fused_params.dst_dt = data_type_t::s8;
                fused_params.quantized_output.enabled = true;
                fused_params.quantized_output.scale
                        = actual_scale.get_raw_handle_unsafe();
                fused_params.quantized_output.scale_dt = scale_dt;

                ASSERT_EQ(normalization_kernel_test(input, quant_output, gamma,
                                  beta, running_mean, running_var,
                                  residual_fused, fused_params, algo),
                        status_t::success);

                const auto *actual_q = static_cast<const int8_t *>(
                        quant_output.get_raw_handle_unsafe());
                const auto *expected_q = static_cast<const int8_t *>(
                        expected_output.get_raw_handle_unsafe());
                int max_q_diff = 0;
                for (size_t i = 0; i < nelems; ++i) {
                    max_q_diff = std::max(max_q_diff,
                            std::abs(static_cast<int>(actual_q[i])
                                    - static_cast<int>(expected_q[i])));
                }
                // The fused call multiplies in a different order than the
                // sequential pipeline, which can move a value across one
                // round-to-nearest tie; no element may differ by more than
                // one S8 step.
                EXPECT_LE(max_q_diff, 1);
                expect_dynamic_quant_scales_close(
                        actual_scale, expected_scale, batch, scale_dt);
                if (norm_type == norm_type_t::FUSED_ADD_RMS_NORM) {
                    EXPECT_EQ(
                            std::memcmp(residual_fused.get_raw_handle_unsafe(),
                                    residual_sequential.get_raw_handle_unsafe(),
                                    nelems * size_of(data_type_t::bf16)),
                            0);
                }
            }
        }
    }
}

TEST(NormalizationDynamicQuant, MatchesSequentialFp32Pipeline) {
    for (norm_algo_t algo : {norm_algo_t::none, norm_algo_t::reference}) {
        check_rms_norm_dynamic_quant(algo);
    }
}

/** @brief norm_params for the standalone RMS_NORM_ADD_RMS_NORM tests below:
 *         f32 first scale, bf16 second scale, two threads.
 */
static norm_params make_rms_add_rms_params(uint64_t batch, uint64_t norm_size,
        data_type_t src_dt, data_type_t dst_dt) {
    norm_params np;
    np.norm_type = norm_type_t::RMS_NORM_ADD_RMS_NORM;
    np.batch = batch;
    np.norm_size = norm_size;
    np.num_channels = 0;
    np.epsilon = 1e-6f;
    np.use_scale = true;
    np.use_shift = false;
    np.src_dt = src_dt;
    np.dst_dt = dst_dt;
    np.gamma_dt = data_type_t::f32;
    np.beta_dt = data_type_t::bf16;
    np.num_threads = 2;
    return np;
}

/** @brief Runs one RMS_NORM_ADD_RMS_NORM case twice, with a separate output
 *         and in place on a copy of the input, and checks that the output and
 *         the updated residual are bit-identical. Returns without checking
 *         when the native F16 path is unsupported on this host.
 */
static void check_rms_add_rms_in_place(
        data_type_t dt, uint64_t batch, uint64_t ns, norm_algo_t algo) {
    tensor_factory_t tensor_factory {};
    const std::vector<uint64_t> shape = {batch, ns};
    const size_t nbytes = batch * ns * size_of(dt);

    auto input_tensor = tensor_factory.uniform_dist_tensor(shape, dt, 2.0f);
    auto output_tensor = tensor_factory.zero_tensor(shape, dt);
    auto inplace_tensor = tensor_factory.zero_tensor(shape, dt);
    void *inplace = inplace_tensor.get_raw_handle_unsafe();
    std::memcpy(inplace, input_tensor.get_raw_handle_unsafe(), nbytes);

    auto residual_tensor = tensor_factory.uniform_dist_tensor(shape, dt, 2.0f);
    auto residual_inplace_tensor = tensor_factory.zero_tensor(shape, dt);
    void *residual_inplace = residual_inplace_tensor.get_raw_handle_unsafe();
    std::memcpy(
            residual_inplace, residual_tensor.get_raw_handle_unsafe(), nbytes);

    auto gamma_tensor
            = tensor_factory.uniform_dist_tensor({ns}, data_type_t::f32, 1.0f);
    auto beta_tensor
            = tensor_factory.uniform_dist_tensor({ns}, data_type_t::bf16, 1.0f);
    tensor_t running_mean_tensor, running_var_tensor;

    norm_params np = make_rms_add_rms_params(batch, ns, dt, dt);
    status_t status = normalization_kernel_test(input_tensor, output_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_tensor, np, algo);
    if (status == status_t::isa_unsupported) { return; }
    ASSERT_EQ(status, status_t::success);

    norm_params np_inplace = make_rms_add_rms_params(batch, ns, dt, dt);
    status = normalization_kernel_test(inplace_tensor, inplace_tensor,
            gamma_tensor, beta_tensor, running_mean_tensor, running_var_tensor,
            residual_inplace_tensor, np_inplace, algo);
    ASSERT_EQ(status, status_t::success);

    EXPECT_EQ(
            std::memcmp(inplace, output_tensor.get_raw_handle_unsafe(), nbytes),
            0)
            << "in-place output differs from separate output";
    EXPECT_EQ(std::memcmp(residual_inplace,
                      residual_tensor.get_raw_handle_unsafe(), nbytes),
            0)
            << "in-place residual differs from separate-output residual";
}

/** @brief RMS_NORM_ADD_RMS_NORM with `output` aliasing `input`.
 *
 *  The output may alias the input when src_dt == dst_dt, which is how
 *  in-place callers use this type, but every TestNormalization case passes a
 *  separate output. Covers the native dispatch and the reference; batch 1
 *  takes the serial row loop and batch 7 the OpenMP one. Native F16 cases
 *  skip on hosts without AVX512-FP16.
 */
TEST(NormalizationRmsAddRms, InPlaceMatchesSeparateOutput) {
    omp_set_num_threads(2);
    for (data_type_t dt :
            {data_type_t::f32, data_type_t::bf16, data_type_t::f16}) {
        for (uint64_t batch : {1, 7}) {
            for (uint64_t ns : {33, 2560}) {
                for (norm_algo_t algo :
                        {norm_algo_t::none, norm_algo_t::reference}) {
                    SCOPED_TRACE(::testing::Message()
                            << "dt=" << dtype_info(dt) << " batch=" << batch
                            << " norm_size=" << ns
                            << " algo=" << algo_to_string(algo));
                    check_rms_add_rms_in_place(dt, batch, ns, algo);
                }
            }
        }
    }
}

/** @brief LayerNorm with direct S8 output against the sequential pipeline
 *         (FP32 LayerNorm output, then per-token dynamic quantization), for
 *         one algorithm, with or without gamma and beta.
 */
static void check_layer_norm_dynamic_quant(
        norm_algo_t algo, bool use_scale, bool use_shift) {
    const std::vector<uint64_t> norm_sizes = {1, 15, 16, 17, 63, 64, 65, 512};
    const std::vector<data_type_t> scale_dtypes
            = {data_type_t::f32, data_type_t::bf16};
    constexpr uint64_t batch = 4;
    tensor_factory_t factory {};

    for (data_type_t scale_dt : scale_dtypes) {
        for (uint64_t norm_size : norm_sizes) {
            SCOPED_TRACE(::testing::Message()
                    << "algo=" << algo_to_string(algo) << ", norm_size="
                    << norm_size << ", scale_dt=" << dtype_info(scale_dt)
                    << ", use_scale=" << use_scale
                    << ", use_shift=" << use_shift);
            const std::vector<uint64_t> shape = {batch, norm_size};
            const size_t nelems = static_cast<size_t>(batch * norm_size);
            auto input = factory.uniform_dist_tensor(
                    shape, data_type_t::bf16, 2.0f);
            auto gamma = factory.uniform_dist_tensor(
                    {norm_size}, data_type_t::f32, 1.0f);
            auto beta = factory.uniform_dist_tensor(
                    {norm_size}, data_type_t::f32, 1.0f);
            auto norm_output = factory.zero_tensor(shape, data_type_t::f32);
            auto quant_output = factory.zero_tensor(shape, data_type_t::s8);
            tensor_t running_mean, running_var, residual;

            norm_params sequential_params;
            sequential_params.norm_type = norm_type_t::LAYER_NORM;
            sequential_params.batch = batch;
            sequential_params.norm_size = norm_size;
            sequential_params.epsilon = 1e-6f;
            sequential_params.use_scale = use_scale;
            sequential_params.use_shift = use_shift;
            sequential_params.src_dt = data_type_t::bf16;
            sequential_params.dst_dt = data_type_t::f32;
            sequential_params.gamma_dt = data_type_t::f32;
            sequential_params.beta_dt = data_type_t::f32;
            sequential_params.num_threads = 2;
            ASSERT_EQ(normalization_kernel_test(input, norm_output, gamma, beta,
                              running_mean, running_var, residual,
                              sequential_params, algo),
                    status_t::success);

            tensor_t expected_output, expected_scale, expected_zp;
            ASSERT_EQ(quant_params_compute(factory, norm_output,
                              data_type_t::f32, data_type_t::s8,
                              {static_cast<int64_t>(batch), 1}, scale_dt,
                              expected_scale, expected_zp, &expected_output),
                    status_t::success);

            auto actual_scale = factory.zero_tensor({batch, 1}, scale_dt);
            norm_params fused_params = sequential_params;
            fused_params.dst_dt = data_type_t::s8;
            fused_params.quantized_output.enabled = true;
            fused_params.quantized_output.scale
                    = actual_scale.get_raw_handle_unsafe();
            fused_params.quantized_output.scale_dt = scale_dt;
            ASSERT_EQ(normalization_kernel_test(input, quant_output, gamma,
                              beta, running_mean, running_var, residual,
                              fused_params, algo),
                    status_t::success);

            const auto *actual_q = static_cast<const int8_t *>(
                    quant_output.get_raw_handle_unsafe());
            const auto *expected_q = static_cast<const int8_t *>(
                    expected_output.get_raw_handle_unsafe());
            int max_q_diff = 0;
            for (size_t i = 0; i < nelems; ++i) {
                max_q_diff = std::max(max_q_diff,
                        std::abs(static_cast<int>(actual_q[i])
                                - static_cast<int>(expected_q[i])));
            }
            EXPECT_LE(max_q_diff, 1);
            expect_dynamic_quant_scales_close(
                    actual_scale, expected_scale, batch, scale_dt);
        }
    }
}

TEST(NormalizationDynamicQuant, LayerNormMatchesSequentialFp32Pipeline) {
    for (norm_algo_t algo : {norm_algo_t::none, norm_algo_t::reference}) {
        for (bool use_scale : {true, false}) {
            for (bool use_shift : {true, false}) {
                check_layer_norm_dynamic_quant(algo, use_scale, use_shift);
            }
        }
    }
}

/** @brief The normalized value is quantized from FP32, not from its BF16
 *         rounding.
 *
 *  gamma = 1 + 2^-12 is exact in FP32 but rounds to 1 in BF16. With inputs of
 *  magnitude 1 the largest normalized value is exactly gamma, so the row scale
 *  must be gamma / 127; rounding through BF16 would give 1 / 127.
 */
TEST(NormalizationDynamicQuant, KeepsFp32PrecisionBeforeQuantization) {
    using zendnnl::common::bfloat16_t;
    const float gamma_value = 1.0f + std::ldexp(1.0f, -12);
    alignas(64) int16_t input[2] = {bfloat16_t::f32_to_bf16_val(1.0f),
            bfloat16_t::f32_to_bf16_val(-1.0f)};
    alignas(64) float gamma[2] = {gamma_value, gamma_value};
    alignas(64) float beta[2] = {0.0f, 0.0f};

    for (norm_type_t norm_type :
            {norm_type_t::RMS_NORM, norm_type_t::LAYER_NORM}) {
        for (norm_algo_t algo : {norm_algo_t::none, norm_algo_t::reference}) {
            SCOPED_TRACE(::testing::Message()
                    << "norm_type=" << norm_type_to_str(norm_type)
                    << ", algo=" << algo_to_string(algo));
            alignas(64) int8_t output[2] {};
            alignas(64) float scale[1] {};

            norm_params params;
            params.norm_type = norm_type;
            params.batch = 1;
            params.norm_size = 2;
            params.epsilon = 1e-12f; // 1 + epsilon == 1 in FP32
            params.src_dt = data_type_t::bf16;
            params.dst_dt = data_type_t::s8;
            params.gamma_dt = data_type_t::f32;
            params.beta_dt = data_type_t::f32;
            params.use_scale = true;
            params.use_shift = norm_type == norm_type_t::LAYER_NORM;
            params.algorithm = algo;
            params.quantized_output.enabled = true;
            params.quantized_output.scale = scale;
            params.quantized_output.scale_dt = data_type_t::f32;

            ASSERT_EQ(normalization_direct(input, output, gamma,
                              params.use_shift ? beta : nullptr, nullptr,
                              nullptr, nullptr, params),
                    status_t::success);
            EXPECT_FLOAT_EQ(scale[0], gamma_value / 127.0f);
            EXPECT_GT(scale[0], 1.0f / 127.0f);
            EXPECT_EQ(output[0], 127);
            EXPECT_EQ(output[1], -127);
        }
    }
}

/** @brief Row scale of a LayerNorm without gamma whose width is not a
 *         multiple of 16.
 *
 *  The AVX-512 kernel loads the last partial block with a zeroing mask. With
 *  no gamma, the zero-filled lanes normalize to -mean / std. For a row whose
 *  mean is far from zero that is larger than every real value, and it must
 *  not reach the row scale.
 */
TEST(NormalizationDynamicQuant, LayerNormWithoutGammaIgnoresMaskedTailLanes) {
    using zendnnl::common::bfloat16_t;
    constexpr float epsilon = 1e-6f;

    for (uint64_t norm_size : {1, 5, 17, 33}) {
        // Values 7.75, 8 and 8.25 (exact in BF16): mean near 8, small spread.
        std::vector<float> x(norm_size);
        std::vector<int16_t> input(norm_size);
        std::vector<float> beta(norm_size, 1.0f);
        for (uint64_t i = 0; i < norm_size; ++i) {
            x[i] = 8.0f + 0.25f * (static_cast<float>(i % 3) - 1.0f);
            input[i] = bfloat16_t::f32_to_bf16_val(x[i]);
        }
        float mean = 0.0f;
        for (float v : x)
            mean += v;
        mean /= static_cast<float>(norm_size);
        float var = 0.0f;
        for (float v : x)
            var += (v - mean) * (v - mean);
        var /= static_cast<float>(norm_size);
        const float inv_std = 1.0f / std::sqrt(var + epsilon);

        for (bool use_shift : {true, false}) {
            std::vector<float> expected(norm_size);
            float absmax = 0.0f;
            for (uint64_t i = 0; i < norm_size; ++i) {
                expected[i]
                        = (x[i] - mean) * inv_std + (use_shift ? 1.0f : 0.0f);
                absmax = std::max(absmax, std::abs(expected[i]));
            }
            const float expected_scale
                    = std::max(std::max(absmax, 1e-10f) / 127.0f, 1e-10f);

            for (norm_algo_t algo :
                    {norm_algo_t::none, norm_algo_t::reference}) {
                SCOPED_TRACE(::testing::Message()
                        << "norm_size=" << norm_size << ", use_shift="
                        << use_shift << ", algo=" << algo_to_string(algo));
                std::vector<int8_t> output(norm_size, 0);
                float scale = 0.0f;

                norm_params params;
                params.norm_type = norm_type_t::LAYER_NORM;
                params.batch = 1;
                params.norm_size = norm_size;
                params.epsilon = epsilon;
                params.src_dt = data_type_t::bf16;
                params.dst_dt = data_type_t::s8;
                params.beta_dt = data_type_t::f32;
                params.use_scale = false;
                params.use_shift = use_shift;
                params.algorithm = algo;
                params.quantized_output.enabled = true;
                params.quantized_output.scale = &scale;
                params.quantized_output.scale_dt = data_type_t::f32;

                ASSERT_EQ(normalization_direct(input.data(), output.data(),
                                  nullptr, use_shift ? beta.data() : nullptr,
                                  nullptr, nullptr, nullptr, params),
                        status_t::success);
                // The kernels sum the row in a different order than this
                // oracle, and the small spread amplifies that difference.
                EXPECT_NEAR(scale, expected_scale, expected_scale * 1e-3f);
                for (uint64_t i = 0; i < norm_size; ++i) {
                    const int want = static_cast<int>(
                            std::nearbyint(expected[i] / expected_scale));
                    EXPECT_LE(std::abs(static_cast<int>(output[i]) - want), 1)
                            << "element " << i;
                }
            }
        }
    }
}

TEST(NormalizationDynamicQuant, RejectsInvalidContract) {
    alignas(64) int16_t input[16] {};
    alignas(64) int8_t output[16] {};
    alignas(64) float gamma[16] {};
    alignas(64) float scales[1] {};

    norm_params params;
    params.norm_type = norm_type_t::RMS_NORM;
    params.batch = 1;
    params.norm_size = 16;
    params.src_dt = data_type_t::bf16;
    params.dst_dt = data_type_t::s8;
    params.gamma_dt = data_type_t::f32;
    params.use_scale = true;
    params.quantized_output.enabled = true;
    params.quantized_output.scale = scales;
    params.quantized_output.scale_dt = data_type_t::f32;

    EXPECT_EQ(normalization_direct(input, output, gamma, nullptr, nullptr,
                      nullptr, nullptr, params),
            status_t::success);
    params.algorithm = norm_algo_t::reference;
    EXPECT_EQ(normalization_direct(input, output, gamma, nullptr, nullptr,
                      nullptr, nullptr, params),
            status_t::success);
    params.algorithm = norm_algo_t::none;

    params.quantized_output.enabled = false;
    params.quantized_output.scale = nullptr;
    EXPECT_EQ(normalization_direct(input, output, gamma, nullptr, nullptr,
                      nullptr, nullptr, params),
            status_t::failure);

    params.quantized_output.enabled = true;
    params.quantized_output.scale = nullptr;
    EXPECT_EQ(normalization_direct(input, output, gamma, nullptr, nullptr,
                      nullptr, nullptr, params),
            status_t::failure);

    params.quantized_output.scale = scales;
    params.dst_dt = data_type_t::bf16;
    EXPECT_EQ(normalization_direct(input, output, gamma, nullptr, nullptr,
                      nullptr, nullptr, params),
            status_t::failure);

    params.dst_dt = data_type_t::s8;
    params.norm_type = norm_type_t::BATCH_NORM;
    EXPECT_EQ(normalization_direct(input, output, gamma, nullptr, nullptr,
                      nullptr, nullptr, params),
            status_t::failure);
}

/** @brief A large gamma with a small input must stay finite: the kernels
 *         multiply the input by gamma before 1/rms, so gamma * (1/rms), which
 *         overflows FP32 here, is never formed.
 */
TEST(NormalizationDynamicQuant, LargeGammaStaysFinite) {
    alignas(64) int16_t input[1]
            = {zendnnl::common::bfloat16_t::f32_to_bf16_val(
                    std::ldexp(1.0f, -10))};
    alignas(64) int8_t output[1] {};
    alignas(64) float gamma[1] = {std::ldexp(1.0f, 120)};
    alignas(64) float scale[1] {};

    norm_params params;
    params.norm_type = norm_type_t::RMS_NORM;
    params.batch = 1;
    params.norm_size = 1;
    params.epsilon = 1e-5f;
    params.src_dt = data_type_t::bf16;
    params.dst_dt = data_type_t::s8;
    params.gamma_dt = data_type_t::f32;
    params.use_scale = true;
    params.quantized_output.enabled = true;
    params.quantized_output.scale = scale;
    params.quantized_output.scale_dt = data_type_t::f32;

    for (norm_algo_t algo : {norm_algo_t::reference, norm_algo_t::none}) {
        SCOPED_TRACE(::testing::Message() << "algo=" << algo_to_string(algo));
        output[0] = 0;
        scale[0] = 0.0f;
        params.algorithm = algo;
        ASSERT_EQ(normalization_direct(input, output, gamma, nullptr, nullptr,
                          nullptr, nullptr, params),
                status_t::success);
        EXPECT_EQ(output[0], 127);
        EXPECT_TRUE(std::isfinite(scale[0]));
        EXPECT_GT(scale[0], 1e30f);
    }
}

/** @brief RMS_NORM_ADD_RMS_NORM rejects aliasing its kernels cannot honor:
 *         an in-place call whose src and dst rows differ in width (one row's
 *         output would overlap another row's input), and a residual aliasing
 *         the input or the output (the row kernels take the residual as
 *         __restrict). These checks are always on, so this also holds with
 *         ZENDNNL_DIAGNOSTICS_ENABLE=0.
 */
TEST(NormalizationRmsAddRms, RejectsUnsupportedAliasing) {
    const uint64_t batch = 4;
    const uint64_t ns = 64;
    const std::vector<uint64_t> shape = {batch, ns};
    tensor_factory_t tensor_factory {};
    omp_set_num_threads(2);

    // Every buffer is f32, the widest type, so a call that is wrongly
    // accepted still stays inside its buffers.
    auto buf_tensor
            = tensor_factory.uniform_dist_tensor(shape, data_type_t::f32, 2.0f);
    auto other_tensor
            = tensor_factory.uniform_dist_tensor(shape, data_type_t::f32, 2.0f);
    auto residual_tensor
            = tensor_factory.uniform_dist_tensor(shape, data_type_t::f32, 2.0f);
    auto gamma_tensor
            = tensor_factory.uniform_dist_tensor({ns}, data_type_t::f32, 1.0f);
    auto beta_tensor
            = tensor_factory.uniform_dist_tensor({ns}, data_type_t::bf16, 1.0f);
    tensor_t running_mean_tensor, running_var_tensor;

    const std::vector<std::pair<data_type_t, data_type_t>> mixed_widths
            = {{data_type_t::bf16, data_type_t::f32},
                    {data_type_t::f32, data_type_t::bf16}};

    for (norm_algo_t algo : {norm_algo_t::none, norm_algo_t::reference}) {
        SCOPED_TRACE(::testing::Message() << "algo=" << algo_to_string(algo));
        for (const auto &[src_dt, dst_dt] : mixed_widths) {
            norm_params np = make_rms_add_rms_params(batch, ns, src_dt, dst_dt);
            EXPECT_EQ(normalization_kernel_test(buf_tensor, buf_tensor,
                              gamma_tensor, beta_tensor, running_mean_tensor,
                              running_var_tensor, residual_tensor, np, algo),
                    status_t::failure)
                    << "in place with src_dt=" << dtype_info(src_dt)
                    << ", dst_dt=" << dtype_info(dst_dt);
        }

        norm_params np = make_rms_add_rms_params(
                batch, ns, data_type_t::f32, data_type_t::f32);
        EXPECT_EQ(normalization_kernel_test(buf_tensor, other_tensor,
                          gamma_tensor, beta_tensor, running_mean_tensor,
                          running_var_tensor, buf_tensor, np, algo),
                status_t::failure)
                << "residual aliasing input";

        np = make_rms_add_rms_params(
                batch, ns, data_type_t::f32, data_type_t::f32);
        EXPECT_EQ(normalization_kernel_test(buf_tensor, other_tensor,
                          gamma_tensor, beta_tensor, running_mean_tensor,
                          running_var_tensor, other_tensor, np, algo),
                status_t::failure)
                << "residual aliasing output";
    }
}
#if defined(ZENDNNL_FUSED_ADD_RMS_F16)
/** @brief Dedicated masked-tail coverage for the native FP16 FusedAddRMSNorm
 *         kernel (only compiled with -DZENDNNL_FUSED_ADD_RMS_F16=ON).
 *
 *  The shared TestNormalization fixture cannot host this case: the native
 *  fused-add FP16 path requires a strict src_dt == dst_dt == gamma_dt == f16
 *  gate, but a gamma_dt=f16 parameter would also fan out to the fixture's
 *  F32_F32 / BF16_* variants, which do not skip on missing F16 ISA and would
 *  therefore fail on non-F16 hosts. This standalone test pins all-f16 dtypes,
 *  loops the same non-multiple-of-32 tail sizes, and skips at runtime when the
 *  host lacks AVX512-FP16 — so it actually exercises the f16x32_load_mask_typed
 *  / f16x32_store_mask_typed shims that only the fused-add kernel uses.
 */
TEST(NormalizationFusedTailF16, MaskedTail) {
    const std::vector<uint64_t> tail_sizes = {1, 31, 33, 47, 63, 95, 129};
    const data_type_t dt = data_type_t::f16;
    const uint64_t batch = 4; // multiple rows over the tail dimension
    tensor_factory_t tensor_factory {};

    for (uint64_t ns : tail_sizes) {
        const std::vector<uint64_t> shape = {batch, ns};
        const uint64_t total_elements = batch * ns;

        auto input_tensor = tensor_factory.uniform_dist_tensor(shape, dt, 2.0f);
        auto output_tensor = tensor_factory.zero_tensor(shape, dt);
        auto output_tensor_ref = tensor_factory.zero_tensor(shape, dt);
        auto gamma_tensor = tensor_factory.uniform_dist_tensor({ns}, dt, 1.0f);
        tensor_t beta_tensor; // RMS family ignores beta
        tensor_t running_mean_tensor, running_var_tensor;

        // Residual is read-modify-written in place by the native kernel; the
        // reference gets an untouched copy of the same initial data.
        auto residual_tensor
                = tensor_factory.uniform_dist_tensor(shape, dt, 2.0f);
        auto residual_tensor_ref = tensor_factory.zero_tensor(shape, dt);
        const size_t elem_bytes = size_of(dt);
        std::memcpy(residual_tensor_ref.get_raw_handle_unsafe(),
                residual_tensor.get_raw_handle_unsafe(),
                total_elements * elem_bytes);

        norm_params np;
        np.norm_type = norm_type_t::FUSED_ADD_RMS_NORM;
        np.batch = batch;
        np.norm_size = ns;
        np.num_channels = 0;
        np.epsilon = 1e-6f;
        np.use_scale = true;
        np.use_shift = false;
        np.src_dt = dt;
        np.dst_dt = dt;
        np.gamma_dt = dt;
        np.beta_dt = dt;
        np.num_threads = 2;
        omp_set_num_threads(np.num_threads);

        status_t status = normalization_kernel_test(input_tensor, output_tensor,
                gamma_tensor, beta_tensor, running_mean_tensor,
                running_var_tensor, residual_tensor, np);
        if (status == status_t::isa_unsupported) {
            GTEST_SKIP() << "F16 not supported: requires F16-capable ISA";
        }

        // Same np (with the accum_type the native dispatch just recorded) so the
        // reference bit-matches the native FP16 accumulation.
        status_t ref_status = normalization_kernel_test(input_tensor,
                output_tensor_ref, gamma_tensor, beta_tensor,
                running_mean_tensor, running_var_tensor, residual_tensor_ref,
                np, norm_algo_t::reference);

        bool ok = (status == status_t::success
                && ref_status == status_t::success);
        if (ok) {
            compare_norm_tensors(output_tensor, output_tensor_ref, shape,
                    total_elements, NORM_F16_TOL, ok);
        }
        EXPECT_TRUE(ok)
                << "FusedAddRMSNorm F16 masked-tail failed for norm_size="
                << ns;
    }
}
#endif // ZENDNNL_FUSED_ADD_RMS_F16
