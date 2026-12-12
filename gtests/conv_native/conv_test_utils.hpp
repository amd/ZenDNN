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

#ifndef GTESTS_CONV_NATIVE_CONV_TEST_UTILS_HPP
#define GTESTS_CONV_NATIVE_CONV_TEST_UTILS_HPP

#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "common/zendnnl_compat.hpp"
#include "gtest_utils.hpp"
#include "lowoha_operators/conv/lowoha_conv.hpp"

namespace conv_test {

using zendnnl::common::data_type_t;
using zendnnl::lowoha::conv::conv_algo_t;
using zendnnl::lowoha::conv::conv_params;
using zendnnl::lowoha::conv::conv_weight_layout_t;

/// The fusion of a case, as ResNet50's blocks fuse: relu; a residual added
/// before an optional relu, as a binary operand (add) or through the output
/// (sum); or none.
enum class fusion_t { none, relu, add, add_relu, sum, sum_relu };

/// A post-op of a case's chain, after its fusion's: an activation of alpha
/// and beta, or a binary add or multiply by an operand of the output's
/// shape and type (a u8 or s8 one of its own scale and zero point).
/// A post-op of a chain: an activation's alpha and beta; a binary one's, when
/// alpha is not 0, its float operand's scale and zero point.
struct post_t {
    zendnnl::common::post_op_type_t type;
    float alpha = 0.0f, beta = 0.0f;
};

/// One convolution: shape, types, filter layout, quantization and fusion.
struct conv_case {
    int64_t n = 1, ih = 8, iw = 8, ic = 16, oc = 32, kh = 3, kw = 3;
    int64_t sh = 1, sw = 1, pt = 1, pl = 1, pb = 1, pr = 1;
    int64_t dh = 1, dw = 1;
    data_type_t src = data_type_t::u8; ///< u8 or s8 (INT8), f32 or bf16
    data_type_t dst = data_type_t::u8;
    /// The residual's type; none takes the output's (u8 or s8 residuals
    /// are dequantized with their own scale and zero point).
    data_type_t residual = data_type_t::none;
    data_type_t bias_dt = data_type_t::f32; ///< none: no bias
    conv_weight_layout_t layout = conv_weight_layout_t::oihw;
    /// Groups of ic / groups input and oc / groups output channels; a
    /// depthwise case has one per input channel, whatever groups holds.
    int64_t groups = 1;
    bool depthwise = false;
    bool per_channel = true; ///< INT8: weight scales per output channel
    fusion_t fusion = fusion_t::relu;
    std::vector<post_t> chain; ///< post-ops after the fusion's, in order
    uint32_t seed = 1;
    int threads = 0; ///< the call's num_threads; 0 leaves OpenMP's

    int64_t oh() const { return (ih + pt + pb - dh * (kh - 1) - 1) / sh + 1; }
    int64_t ow() const { return (iw + pl + pr - dw * (kw - 1) - 1) / sw + 1; }
    int64_t g() const { return depthwise ? ic : groups; }
    bool int8() const {
        return src == data_type_t::u8 || src == data_type_t::s8;
    }
    std::string name() const;
};

/// Storage aligned to 64 bytes, as a framework's tensors are: the kernels'
/// whole-line stores take aligned rows.
template <typename T>
struct aligned64_allocator {
    using value_type = T;
    aligned64_allocator() = default;
    template <typename U>
    aligned64_allocator(const aligned64_allocator<U> &) {}
    T *allocate(size_t n) {
        const size_t bytes = (n * sizeof(T) + 63) / 64 * 64;
        void *p = zendnnl_aligned_alloc(64, bytes > 0 ? bytes : 64);
        if (p == nullptr) throw std::bad_alloc();
        return static_cast<T *>(p);
    }
    void deallocate(T *p, size_t) { zendnnl_aligned_free(p); }
    template <typename U>
    bool operator==(const aligned64_allocator<U> &) const {
        return true;
    }
    template <typename U>
    bool operator!=(const aligned64_allocator<U> &) const {
        return false;
    }
};

/// The bytes of a tensor of a case.
using bytes_t = std::vector<uint8_t, aligned64_allocator<uint8_t>>;

/// The buffers of a case and its parameters for conv_direct.
struct conv_data {
    bytes_t input, filter, bias, output, residual;
    std::vector<float> src_scale, wei_scale, dst_scale;
    std::vector<int32_t> src_zp, dst_zp;
    float residual_scale = 1.0f;
    int32_t residual_zp = 0;
    /// The operand of each binary post-op of the chain, in order, with its
    /// scale and zero point.
    std::vector<bytes_t> operands;
    std::vector<float> operand_scale;
    std::vector<int32_t> operand_zp;
    /// The oracle's output, in f64 before any requantization.
    std::vector<double> expected;
};

/// An output starts as kCanaryByte (a sum's as its residual), followed by
/// kGuardBytes of kGuardByte that no call may write.
inline constexpr uint8_t kCanaryByte = 0x5a;
inline constexpr uint8_t kGuardByte = 0xa5;
inline constexpr size_t kGuardBytes = 64;

/// How close to a half step a quantized output may round either way: the
/// kernels compute in f32, the oracle in f64.
inline constexpr double kNearHalfStep = 1e-3;

/// Deterministic data for c; the output quantization is chosen from the
/// oracle's range so that quantized outputs spread over the type. The
/// output is reset (reset_output).
conv_data make_data(const conv_case &c);

/// d.output as a call finds it: the canary (a sum's residual), then the
/// guard.
void reset_output(const conv_case &c, conv_data &d);

/// conv_params for c over d with algorithm algo.
conv_params make_params(const conv_case &c, conv_data &d, conv_algo_t algo);

/// Runs c on algo into d.output, reset first; the status of conv_direct.
/// weights_const lets the algorithms cache the filter by its address, which
/// only holds while d.filter lives and keeps its values.
zendnnl::error_handling::status_t run_conv(const conv_case &c, conv_data &d,
        conv_algo_t algo, bool weights_const = false);

/// Checks d.output against the oracle: a quantized output is the oracle's
/// value rounded half to even, either neighbour only within kNearHalfStep
/// of a half step; a float one within tol of the largest magnitude (a bf16
/// one within 8e-3); the guard holds. An empty string when it holds, else
/// what differs where.
std::string check_output(
        const conv_case &c, const conv_data &d, double tol = 1e-5);

/// Checks two runs' outputs of c (each with its guard) against each other:
/// quantized ones apart by one step in at most one element of a thousand,
/// float ones as check_output.
std::string compare_outputs(const conv_case &c, const bytes_t &a,
        const bytes_t &b, double tol = 1e-5);

/// The output, element i, as f64 (u8 / s8 as their integer values).
double output_value(const conv_case &c, const bytes_t &out, size_t i);

/// INT8 cases: every filter layout, kernel shape, stride and padding of a
/// CNN's convolutions (ResNet50's stem among them), u8 and s8 inputs and
/// outputs, f32 and bf16 outputs, each fusion, odd channel counts.
std::vector<conv_case> int8_cases();

/// BF16 cases: f32 and bf16 outputs, float residuals, the same shapes.
std::vector<conv_case> bf16_cases();

/// Post-op chain cases: each activation (leaky relu, clip, elu, both gelus,
/// swish, sigmoid, tanh), binary multiply, and chains no kernel fuses
/// (relu before an add, an activation after a residual), over u8, s8, f32
/// and bf16 outputs of INT8 and BF16 convolutions.
std::vector<conv_case> chain_cases();

/// Grouped and depthwise convolutions of popular CNNs' shapes, INT8 and
/// float, in each filter layout.
std::vector<conv_case> grouped_cases();

/// Whole 64-column rows of a bf16 output after a residual, the default tile
/// of a residual layer: two tiles (OC 128, a residual add and a sum), a pair
/// and a lone block (OC 96), and an INT8 call's bf16 output (OC 64).
std::vector<conv_case> bf16_row_cases();

/// The environment variable name set to value (unset for nullptr) while it
/// lives; its earlier value afterwards.
class env_scope_t {
public:
    env_scope_t(const char *name, const char *value) : name_(name) {
        if (const char *p = std::getenv(name)) {
            had_ = true;
            prev_ = p;
        }
        if (value)
            setenv(name, value, 1);
        else
            unsetenv(name);
    }
    ~env_scope_t() {
        if (had_)
            setenv(name_, prev_.c_str(), 1);
        else
            unsetenv(name_);
    }
    env_scope_t(const env_scope_t &) = delete;
    env_scope_t &operator=(const env_scope_t &) = delete;

private:
    const char *name_;
    bool had_ = false;
    std::string prev_;
};

} // namespace conv_test

#endif // GTESTS_CONV_NATIVE_CONV_TEST_UTILS_HPP
