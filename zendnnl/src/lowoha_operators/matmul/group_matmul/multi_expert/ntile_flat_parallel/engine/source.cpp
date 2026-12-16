/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/source.hpp"

#include <immintrin.h>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/kernel/nr32_epilogue.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "lowoha_operators/reorder/reorder_data_type/dynamic_quant_impl/dynamic_kernels.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

source_spec source_of(
        const nr32::pack_layout &layout, const nr32::tile_plan &plan) {
    source_spec s;
    s.s8 = layout.format().src == data_type_t::s8;
    s.f16 = layout.format().src == data_type_t::f16;
    s.groups = plan.src_scales(layout);
    s.u8 = s.s8 && plan.src_u8;
    s.elem = layout.format().src_bytes();
    return s;
}

void quantize_row(const source_spec &spec, const uint16_t *in, const int len,
        source_rows &out, const int r) {
    int8_t *const row = reinterpret_cast<int8_t *>(out.row(spec, r, len));
    float *const scale = out.row_scales(spec, r);
    const int run = len / spec.groups;
    for (int i = 0; i < spec.groups; ++i) {
        reorder::dynamic_per_token_quant_bf16_s8_native(
                in + i * run, row + i * run, scale + i, 1, run);
    }
    if (spec.u8) flip_to_u8(reinterpret_cast<uint8_t *>(row), len);
}

void quantize_row(const source_spec &spec, const float *in, const int len,
        source_rows &out, const int r) {
    int8_t *const row = reinterpret_cast<int8_t *>(out.row(spec, r, len));
    float *const scale = out.row_scales(spec, r);
    const int run = len / spec.groups;
    for (int i = 0; i < spec.groups; ++i) {
        reorder::dynamic_per_token_quant_f32_s8_native(
                in + i * run, row + i * run, scale + i, 1, run);
    }
    if (spec.u8) flip_to_u8(reinterpret_cast<uint8_t *>(row), len);
}

ZENDNNL_TARGET("avx512f,avx512bw,avx512vl,fma")
void convert_row(const source_spec &spec, const float *in, const int len,
        source_rows &out, const int r) {
    auto *const row = reinterpret_cast<uint16_t *>(out.row(spec, r, len));
    for (int c = 0; c < len; c += 16) {
        const __mmask16 lanes = nr32::kernel::mask16(len - c);
        const __m512 v = _mm512_maskz_loadu_ps(lanes, in + c);
        if (spec.f16) {
            nr32::kernel::store_f16(row + c, v, len - c);
            continue;
        }
        // The kernels' rounding carries a NaN with a large payload into the
        // sign or the exponent; a NaN stays a quiet NaN of its sign.
        const __mmask16 nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
        const __m256i quiet = _mm256_or_si256(
                _mm512_cvtepi32_epi16(
                        _mm512_srli_epi32(_mm512_castps_si512(v), 16)),
                _mm256_set1_epi16(0x0040));
        _mm256_mask_storeu_epi16(row + c, lanes,
                _mm256_mask_blend_epi16(
                        nan, nr32::kernel::f32_to_bf16x16(v), quiet));
    }
}

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
