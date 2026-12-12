/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#include "lowoha_operators/conv/conv_native/common/conv_native_epilogue.hpp"

#include <immintrin.h>
#include "lowoha_operators/conv/conv_native/common/conv_native_fused.hpp"
#include "lowoha_operators/matmul/matmul_native/common/avx512_math.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

using matmul::native::avx512_exp;
using matmul::native::avx512_mul_unfused;
using matmul::native::avx512_sigmoid;
using matmul::native::avx512_store_op;
using matmul::native::avx512_swish;
using matmul::native::avx512_tanh;
using matmul::native::fused_postop_t;

ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline __m512 operand(const conv_epi_op_t &op, data_type_t dt, const void *buff,
        int64_t off, __mmask16 mask) {
    const __m512 v = conv_load_f32(buff, dt, off, mask);
    return _mm512_mul_ps(
            _mm512_sub_ps(v, _mm512_set1_ps(static_cast<float>(op.zp))),
            _mm512_set1_ps(op.scale));
}

/// max(0, min(1, alpha * v + beta)), the product rounded before the sum as
/// in the reference and matmul (a fused one can differ past rounding where
/// they cancel); NaN gives 0 (max takes its second operand).
ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline __m512 hard_sigmoid(const conv_epi_op_t &op, __m512 v) {
    const __m512 t
            = _mm512_add_ps(avx512_mul_unfused(v, _mm512_set1_ps(op.alpha)),
                    _mm512_set1_ps(op.beta));
    return _mm512_min_ps(
            _mm512_max_ps(t, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
}

ZENDNNL_INLINE_TARGET(CONV_FUSED_TARGET)
inline __m512 apply_op(const conv_epi_op_t &op, const conv_epilogue_t &e,
        __m512 v, int64_t off, __mmask16 mask) {
    const __m512 zero = _mm512_setzero_ps();
    switch (op.type) {
        case post_op_type_t::relu: return _mm512_max_ps(v, zero);
        case post_op_type_t::leaky_relu: {
            const __mmask16 neg = _mm512_cmp_ps_mask(v, zero, _CMP_LT_OQ);
            return _mm512_mask_mul_ps(v, neg, v, _mm512_set1_ps(op.alpha));
        }
        case post_op_type_t::clip:
            return _mm512_min_ps(_mm512_max_ps(v, _mm512_set1_ps(op.alpha)),
                    _mm512_set1_ps(op.beta));
        case post_op_type_t::elu: {
            const __mmask16 neg = _mm512_cmp_ps_mask(v, zero, _CMP_LT_OQ);
            const __m512 em1 = _mm512_sub_ps(avx512_exp(v), _mm512_set1_ps(1));
            return _mm512_mask_mul_ps(v, neg, em1, _mm512_set1_ps(op.alpha));
        }
        case post_op_type_t::gelu_tanh:
            return avx512_store_op(v, fused_postop_t::gelu_tanh);
        case post_op_type_t::gelu_erf:
            return avx512_store_op(v, fused_postop_t::gelu_erf);
        case post_op_type_t::swish:
            return avx512_swish(v, op.alpha == 0.0f ? 1.0f : op.alpha);
        case post_op_type_t::sigmoid: return avx512_sigmoid(v);
        case post_op_type_t::tanh: return avx512_tanh(v);
        case post_op_type_t::hardswish:
            return _mm512_mul_ps(v, hard_sigmoid(op, v));
        case post_op_type_t::hardsigmoid: return hard_sigmoid(op, v);
        case post_op_type_t::binary_add:
            return _mm512_add_ps(v, operand(op, op.dt, op.buff, off, mask));
        case post_op_type_t::binary_mul:
            return _mm512_mul_ps(v, operand(op, op.dt, op.buff, off, mask));
        case post_op_type_t::sum:
            return _mm512_add_ps(v, operand(op, e.dst_dt, e.dst, off, mask));
        default: return v;
    }
}

} // namespace

bool conv_epilogue_takes(post_op_type_t type) {
    switch (type) {
        case post_op_type_t::relu:
        case post_op_type_t::leaky_relu:
        case post_op_type_t::clip:
        case post_op_type_t::elu:
        case post_op_type_t::gelu_tanh:
        case post_op_type_t::gelu_erf:
        case post_op_type_t::swish:
        case post_op_type_t::sigmoid:
        case post_op_type_t::tanh:
        case post_op_type_t::hardswish:
        case post_op_type_t::hardsigmoid:
        case post_op_type_t::binary_add:
        case post_op_type_t::binary_mul:
        case post_op_type_t::sum: return true;
        default: return false;
    }
}

bool conv_fuse_epilogue(const conv_epilogue_t &e, conv_fused_epi_t &f) {
    f = conv_fused_epi_t {};
    f.dst = e.dst;
    f.dst_dt = e.dst_dt;
    f.inv_scale = e.inv_scale;
    f.zp = e.zp;
    size_t i = 0;
    if (i < e.ops.size()
            && (e.ops[i].type == post_op_type_t::binary_add
                    || e.ops[i].type == post_op_type_t::sum)) {
        const conv_epi_op_t &op = e.ops[i++];
        const bool sum = op.type == post_op_type_t::sum;
        f.res = sum ? e.dst : op.buff;
        f.res_dt = sum ? e.dst_dt : op.dt;
        f.res_scale = op.scale;
        f.res_zp = op.zp;
    }
    if (i < e.ops.size() && e.ops[i].type == post_op_type_t::relu) {
        f.relu = true;
        ++i;
    }
    return i == e.ops.size();
}

ZENDNNL_TARGET(CONV_FUSED_TARGET)
void conv_epilogue_tile(const conv_epilogue_t &e, const float *c, int ldc,
        int mr, const int64_t *pix, int64_t oc0, int ncols) {
    for (int m = 0; m < mr; ++m) {
        if (pix[m] < 0) continue;
        const int64_t row = pix[m] * e.ld + oc0;
        for (int j = 0; j < ncols; j += 16) {
            const __mmask16 mask = conv_lanes(ncols - j);
            __m512 v = _mm512_maskz_loadu_ps(mask, c + m * ldc + j);
            for (const conv_epi_op_t &op : e.ops)
                v = apply_op(op, e, v, row + j, mask);
            conv_store(e.dst, e.dst_dt, e.inv_scale, e.zp, row + j, v, mask);
        }
    }
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
