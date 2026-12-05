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

#ifndef LOWOHA_CONV_NATIVE_RUN_HPP
#define LOWOHA_CONV_NATIVE_RUN_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "common/bfloat16.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_kernels.hpp"
#include "lowoha_operators/conv/conv_native/looper/conv_native_looper.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

// The staging and per-channel helpers the steps of a family's module share
// (families/<type>/<type>_exec.hpp).  A module's steps run in the looper's
// region: its kernel calls inlined into the looper's instantiation for the
// family, taking the values of each call in place; its staging out of line.

/// Rows [r0, r1) of p's staged input (images of ihs x iws pixels of ic_pad
/// elements): the padding and the channels past IC hold pad.
template <typename T>
inline void conv_stage_rows(const conv_problem_t &p, const T *src, T *dst,
        int64_t ihs, int64_t iws, T pad, int64_t r0, int64_t r1) {
    const int64_t cp = p.ic_pad;
    // The staged columns of input columns 0 .. IW - 1.
    const int64_t x0 = std::min<int64_t>(p.pl, iws);
    const int64_t x1 = std::clamp<int64_t>(p.pl + p.iw, x0, iws);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t n = r / ihs;
        const int64_t ih = r % ihs - p.pt;
        T *row = dst + r * iws * cp;
        if (ih < 0 || ih >= p.ih) {
            std::fill(row, row + iws * cp, pad);
            continue;
        }
        std::fill(row, row + x0 * cp, pad);
        std::fill(row + x1 * cp, row + iws * cp, pad);
        const T *in = src + ((n * p.ih + ih) * p.iw + (x0 - p.pl)) * p.ic;
        T *out = row + x0 * cp;
        if (cp == p.ic) {
            std::memcpy(out, in, (x1 - x0) * cp * sizeof(T));
        } else if (sizeof(T) == 1 && p.ic == 3 && cp == 4) {
            const auto *s = reinterpret_cast<const uint8_t *>(in);
            const uint32_t hi = static_cast<uint32_t>(pad) << 24;
            for (int64_t x = 0; x < x1 - x0; ++x, s += 3) {
                const uint32_t v = s[0] | (uint32_t(s[1]) << 8)
                        | (uint32_t(s[2]) << 16) | hi;
                std::memcpy(out + x * 4, &v, 4);
            }
        } else {
            for (int64_t x = 0; x < x1 - x0; ++x) {
                std::memcpy(out + x * cp, in + x * p.ic, p.ic * sizeof(T));
                std::fill(out + x * cp + p.ic, out + (x + 1) * cp, pad);
            }
        }
    }
}

/// conv_stage_rows of an f32 input, quantized on the way
/// (conv_quantize_pixels).
inline void conv_stage_rows_f32(const conv_problem_t &p, const float *src,
        uint8_t *dst, int64_t ihs, int64_t iws, int32_t zp, float inv,
        int64_t r0, int64_t r1) {
    const int64_t cp = p.ic_pad;
    const uint8_t pad = static_cast<uint8_t>(zp);
    const int64_t x0 = std::min<int64_t>(p.pl, iws);
    const int64_t x1 = std::clamp<int64_t>(p.pl + p.iw, x0, iws);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t n = r / ihs;
        const int64_t ih = r % ihs - p.pt;
        uint8_t *row = dst + r * iws * cp;
        if (ih < 0 || ih >= p.ih) {
            std::fill(row, row + iws * cp, pad);
            continue;
        }
        std::fill(row, row + x0 * cp, pad);
        std::fill(row + x1 * cp, row + iws * cp, pad);
        conv_quantize_pixels(
                src + ((n * p.ih + ih) * p.iw + (x0 - p.pl)) * p.ic, x1 - x0,
                static_cast<int>(p.ic), static_cast<int>(cp), row + x0 * cp,
                inv, zp, p.src_signed);
    }
}

/// n per-channel values of buff (f32 or bf16) into out; per tensor (not
/// per_channel), its one value n times.
inline void conv_read_channels(const void *buff, data_type_t dt,
        bool per_channel, int64_t n, float *out) {
    const auto at = [&](int64_t i) {
        return dt == data_type_t::bf16
                ? zendnnl::common::bfloat16_t::bf16_to_f32_val(
                          static_cast<const int16_t *>(buff)[i])
                : static_cast<const float *>(buff)[i];
    };
    if (buff == nullptr) {
        std::fill(out, out + n, 1.0f);
    } else if (!per_channel) {
        std::fill(out, out + n, at(0));
    } else if (dt == data_type_t::bf16) {
        for (int64_t c = 0; c < n; ++c)
            out[c] = at(c);
    } else {
        std::memcpy(out, buff, static_cast<size_t>(n) * sizeof(float));
    }
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_RUN_HPP
